"""SQLite warehouse loader and named analytical SQL executor."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from fraudgraph.data_generator import GeneratedDataset

_QUERY_HEADER_RE = re.compile(r"^--\s*@name:\s*([a-zA-Z0-9_]+)\s*$")


def _sql_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sql"


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign-key enforcement enabled."""
    path = Path(db_path)
    if str(db_path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(conn: sqlite3.Connection, schema_path: str | Path | None = None) -> None:
    """Execute DDL schema script to create warehouse tables, indexes, and views."""
    path = Path(schema_path) if schema_path else _sql_dir() / "schema.sql"
    conn.executescript(path.read_text(encoding="utf-8"))
    conn.commit()


def load_dataset(conn: sqlite3.Connection, dataset: GeneratedDataset) -> None:
    """Bulk-load GeneratedDataset relational tables into SQLite respecting FK order."""
    # Disable FK checks only during ordered batch load, then validate integrity after
    conn.execute("PRAGMA foreign_keys = OFF;")
    dataset.accounts.to_sql("accounts", conn, if_exists="append", index=False)
    dataset.merchants.to_sql("merchants", conn, if_exists="append", index=False)
    dataset.devices.to_sql("devices", conn, if_exists="append", index=False)
    dataset.fraud_rings.to_sql("fraud_rings", conn, if_exists="append", index=False)
    dataset.account_device_links.to_sql("account_device_links", conn, if_exists="append", index=False)
    dataset.transactions.to_sql("transactions", conn, if_exists="append", index=False)
    conn.execute("PRAGMA foreign_keys = ON;")
    violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
    if violations:
        raise RuntimeError(f"Foreign key violations detected after load: {violations[:5]}")
    conn.commit()


def parse_named_queries(sql_path: str | Path | None = None) -> dict[str, str]:
    """Parse `-- @name: query_name` blocks from a SQL script file."""
    path = Path(sql_path) if sql_path else _sql_dir() / "typologies.sql"
    queries: dict[str, str] = {}
    current_name: str | None = None
    buf: list[str] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        match = _QUERY_HEADER_RE.match(line.strip())
        if match:
            if current_name and buf:
                queries[current_name] = "\n".join(buf).strip()
            current_name = match.group(1)
            buf = []
        elif current_name is not None:
            buf.append(line)

    if current_name and buf:
        queries[current_name] = "\n".join(buf).strip()
    return queries


def extract_sql_features(
    conn: sqlite3.Connection,
    max_day: int,
    cutoff_ts: str,
    reporting_threshold: float,
    struct_low: float,
    struct_high: float,
    sql_path: str | Path | None = None,
) -> pd.DataFrame:
    """Execute point-in-time SQL window-function feature extraction."""
    path = Path(sql_path) if sql_path else _sql_dir() / "features.sql"
    query = path.read_text(encoding="utf-8")
    params = {
        "max_day": int(max_day),
        "cutoff_ts": cutoff_ts,
        "reporting_threshold": float(reporting_threshold),
        "struct_low": float(struct_low),
        "struct_high": float(struct_high),
    }
    return pd.read_sql_query(query, conn, params=params)


def run_typology_queries(
    conn: sqlite3.Connection,
    max_day: int,
    cutoff_ts: str,
    reporting_threshold: float,
    struct_low: float,
    struct_high: float,
    sql_path: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Run all standalone analytical SQL typology queries and return DataFrames."""
    queries = parse_named_queries(sql_path)
    params = {
        "max_day": int(max_day),
        "cutoff_ts": cutoff_ts,
        "reporting_threshold": float(reporting_threshold),
        "struct_low": float(struct_low),
        "struct_high": float(struct_high),
    }
    results: dict[str, pd.DataFrame] = {}
    for name, sql_text in queries.items():
        if name == "sar_queue_summary":
            continue
        results[name] = pd.read_sql_query(sql_text, conn, params=params)
    return results


def compute_sql_typology_scores(
    account_ids: list[str],
    typology_results: dict[str, pd.DataFrame],
    transactions_df: pd.DataFrame,
    max_day: int,
) -> pd.DataFrame:
    """Aggregate SQL typology query hits into explainable per-account signal flags and score."""
    idx_map = {aid: i for i, aid in enumerate(account_ids)}
    n = len(account_ids)

    cycle_hits = [0] * n
    smurf_hits = [0] * n
    mule_hits = [0] * n
    emulator_hits = [0] * n
    collusive_hits = [0] * n
    bustout_hits = [0] * n

    # Circular layering cycles
    cyc_df = typology_results.get("circular_layering_cycles", pd.DataFrame())
    if not cyc_df.empty:
        for path in cyc_df["cycle_path"].dropna():
            for node in str(path).split("|"):
                if node in idx_map:
                    cycle_hits[idx_map[node]] += 1

    # Smurfing / structuring
    smurf_df = typology_results.get("smurfing_structuring", pd.DataFrame())
    if not smurf_df.empty:
        for aid in smurf_df["account_id"].dropna():
            if aid in idx_map:
                smurf_hits[idx_map[aid]] += 1

    # Mule funnel hubs
    mule_df = typology_results.get("mule_funnel_hubs", pd.DataFrame())
    if not mule_df.empty:
        for aid in mule_df["account_id"].dropna():
            if aid in idx_map:
                mule_hits[idx_map[aid]] += 1

    # Shared emulator/device clusters
    dev_df = typology_results.get("shared_device_rings", pd.DataFrame())
    if not dev_df.empty:
        for _, row in dev_df.iterrows():
            if int(row.get("is_emulator", 0)) == 1:
                for aid in str(row.get("account_ids_csv", "")).split(","):
                    aid = aid.strip()
                    if aid in idx_map:
                        emulator_hits[idx_map[aid]] += 1

    # Collusive merchant buyer exposure
    merch_df = typology_results.get("collusive_merchants", pd.DataFrame())
    if not merch_df.empty:
        flagged_merchants = set(merch_df["merchant_id"].dropna().tolist())
        scoped = transactions_df[
            (transactions_df["day_index"] < max_day)
            & (transactions_df["merchant_id"].isin(flagged_merchants))
            & (transactions_df["tx_type"] == "refund")
        ]
        for aid in scoped["src_account_id"].unique():
            if aid in idx_map:
                collusive_hits[idx_map[aid]] += 1

    # Bust-out reactivation
    bo_df = typology_results.get("bust_out_reactivation", pd.DataFrame())
    if not bo_df.empty:
        for aid in bo_df["account_id"].dropna():
            if aid in idx_map:
                bustout_hits[idx_map[aid]] += 1

    scores = []
    for i in range(n):
        raw = (
            min(cycle_hits[i], 3) * 0.28
            + (0.45 if smurf_hits[i] > 0 else 0.0)
            + (0.55 if mule_hits[i] > 0 else 0.0)
            + (0.55 if emulator_hits[i] > 0 else 0.0)
            + (0.48 if collusive_hits[i] > 0 else 0.0)
            + (0.52 if bustout_hits[i] > 0 else 0.0)
        )
        scores.append(float(min(1.0, raw)))

    return pd.DataFrame(
        {
            "account_id": account_ids,
            "sql_cycle_hits": cycle_hits,
            "sql_smurf_hit": [int(x > 0) for x in smurf_hits],
            "sql_mule_hub_hit": [int(x > 0) for x in mule_hits],
            "sql_emulator_cluster_hit": [int(x > 0) for x in emulator_hits],
            "sql_collusive_merchant_hit": [int(x > 0) for x in collusive_hits],
            "sql_bustout_hit": [int(x > 0) for x in bustout_hits],
            "sql_typology_score": scores,
        }
    )


def save_alerts_and_run(
    conn: sqlite3.Connection,
    alerts_df: pd.DataFrame,
    run_records: list[dict[str, Any]],
) -> None:
    """Persist scored alerts and model run metrics back into SQLite."""
    conn.execute("DELETE FROM fraud_alerts;")
    conn.execute("DELETE FROM model_runs;")
    alerts_df.to_sql("fraud_alerts", conn, if_exists="append", index=False)
    if run_records:
        pd.DataFrame(run_records).to_sql("model_runs", conn, if_exists="append", index=False)
    conn.commit()


_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|TRUNCATE|GRANT|REVOKE)\b",
    re.IGNORECASE,
)


def execute_safe_sql(
    conn: sqlite3.Connection,
    sql_query: str,
    params: dict[str, Any] | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """Execute a strictly read-only SELECT / WITH query against SQLite."""
    cleaned = sql_query.strip()
    # Strip trailing semicolon only
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")
    if ";" in cleaned:
        raise ValueError("Only a single read-only SQL statement is permitted.")
    # Strip SQL comments before keyword inspection
    no_comments = re.sub(r"--[^\n]*", " ", cleaned)
    no_comments = re.sub(r"/\*.*?\*/", " ", no_comments, flags=re.DOTALL).strip()
    if not re.match(r"^(SELECT|WITH)\b", no_comments, flags=re.IGNORECASE):
        raise ValueError("Only SELECT or WITH (CTE) read-only queries are allowed.")
    if _FORBIDDEN_SQL_RE.search(no_comments):
        raise ValueError("Query contains a disallowed write or administrative SQL keyword.")

    conn.execute("PRAGMA query_only = ON;")
    try:
        cur = conn.execute(cleaned, params or {})
        cols = [d[0] for d in (cur.description or [])]
        raw_rows = cur.fetchmany(max(1, min(limit, 500)))
        rows = [{cols[i]: r[i] for i in range(len(cols))} for r in raw_rows]
        return {"columns": cols, "row_count": len(rows), "truncated": len(rows) == max(1, min(limit, 500)), "rows": rows}
    finally:
        conn.execute("PRAGMA query_only = OFF;")


def explain_safe_sql(
    conn: sqlite3.Connection,
    sql_query: str,
    params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return SQLite EXPLAIN QUERY PLAN rows for a validated read-only SELECT/WITH query."""
    cleaned = sql_query.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    # Reuse strict validation via no-op check
    no_comments = re.sub(r"--[^\n]*", " ", cleaned)
    no_comments = re.sub(r"/\*.*?\*/", " ", no_comments, flags=re.DOTALL).strip()
    if not cleaned or ";" in cleaned or not re.match(r"^(SELECT|WITH)\b", no_comments, flags=re.IGNORECASE):
        raise ValueError("Only a single read-only SELECT or WITH query can be explained.")
    if _FORBIDDEN_SQL_RE.search(no_comments):
        raise ValueError("Query contains a disallowed write or administrative SQL keyword.")
    cur = conn.execute(f"EXPLAIN QUERY PLAN {cleaned}", params or {})
    cols = [d[0] for d in (cur.description or [])]
    return [{cols[i]: r[i] for i in range(len(cols))} for r in cur.fetchall()]


def get_database_schema_summary(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return table/view names, columns, and row counts for the live SQL console."""
    objects = conn.execute(
        "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY type, name"
    ).fetchall()
    out: list[dict[str, Any]] = []
    for obj in objects:
        name = str(obj[0])
        otype = str(obj[1])
        cols = [str(r[1]) for r in conn.execute(f"PRAGMA table_info({name})").fetchall()]
        cnt = int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]) if otype == "table" else None
        out.append({"name": name, "type": otype, "columns": cols, "row_count": cnt})
    return out
