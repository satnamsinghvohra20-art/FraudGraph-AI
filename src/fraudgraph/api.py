"""Production FastAPI service for FraudGraph AI.

Provides:
  - Live real-data CSV upload & full SQL + Graph + ML fraud ring detection (`POST /api/v1/analyze`)
  - Live read-only SQLite SQL query workbench (`POST /api/v1/sql`, `GET /api/v1/schema`)
  - Real-time single-event fraud risk scoring (`POST /api/v1/score`)
  - Real-format CSV sample downloads (`GET /api/v1/sample-csv`)
  - Preloaded SQLite warehouse hydrated cleanly on local OR serverless cold start
  - Full interactive Investigator Web Console (`GET /`, `GET /dashboard`)
"""

from __future__ import annotations

import json
import os
import platform
import sqlite3
import tempfile
from threading import Lock
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from fraudgraph.analyzer import (
    MAX_CSV_BYTES,
    analyze_dataset_live,
    build_default_warehouse_csv,
    compute_amount_histogram,
    compute_benford_analysis,
    compute_daily_timeline,
    compute_psi_drift,
    ingest_csv_to_dataset,
    summarize_detected_cycles,
)
from fraudgraph.config import load_config, resolve_repo_path
from fraudgraph.database import (
    connect,
    execute_safe_sql,
    explain_safe_sql,
    get_database_schema_summary,
    parse_named_queries,
)
from fraudgraph.graph_engine import detect_directed_cycles
from fraudgraph.scoring import TransactionScoreRequest, score_transaction_batch, score_transaction_event
from scipy import sparse
from fraudgraph.merchant import router as merchant_router

app = FastAPI(
    title="FraudGraph AI API",
    version="3.2.0",
    description="Real coordinated financial fraud detection engine: CSV upload, Benford forensics, PSI drift monitoring, cycle explorer, live SQLite SQL console, batch scoring, triage API, and GraphSAGE-3x GNN.",
)

app.include_router(merchant_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_and_observability_middleware(request: Request, call_next: Any) -> Any:
    """Attach request ID, server latency header, and hardening security headers."""
    req_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response

_TMP_DIR = Path(tempfile.gettempdir()) / "fraudgraph_ai"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
_DEFAULT_TMP_DB = _TMP_DIR / "fraudgraph_default.db"
_RUNTIME_MODE = "vercel-serverless-python" if os.environ.get("VERCEL") else "python-server"


class AnalyzeRequest(BaseModel):
    csv_text: str = Field(..., min_length=10, description="Raw CSV file contents")
    mapping: dict[str, str | None] | None = Field(default=None, description="Optional manual column mapping overrides")
    reporting_threshold: float = Field(default=10000.0, gt=0)


class LiveSQLRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Read-only SELECT or WITH SQL query")
    dataset_id: str | None = Field(default=None, description="Optional uploaded dataset ID")
    csv_text: str | None = Field(default=None, description="Optional fallback CSV text if serverless instance is cold")
    limit: int = Field(default=100, ge=1, le=500)


class BatchScoreRequest(BaseModel):
    events: list[TransactionScoreRequest] = Field(..., min_length=1, max_length=500)


class TriageDecisionRequest(BaseModel):
    account_id: str = Field(..., min_length=1, max_length=128)
    status: str = Field(..., pattern="^(OPEN|CONFIRMED_FRAUD|ESCALATED_SAR|FALSE_POSITIVE)$")
    note: str = Field(default="", max_length=500)
    dataset_id: str | None = Field(default=None)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _paths() -> dict[str, Any]:
    cfg = load_config()
    root = _repo_root()
    local_db = resolve_repo_path(cfg["data"]["db_path"])
    reports_dir = root / cfg["outputs"]["reports_dir"]
    if not reports_dir.exists():
        reports_dir = resolve_repo_path(cfg["outputs"]["reports_dir"])
    site_dir = root / cfg["outputs"].get("site_dir", "site")
    if not site_dir.exists():
        site_dir = resolve_repo_path(cfg["outputs"].get("site_dir", "site"))
    return {
        "local_db": local_db,
        "reports": reports_dir,
        "site": site_dir,
        "reporting_threshold": float(cfg["data"]["reporting_threshold"]),
        "struct_low": float(cfg["data"]["structuring_low"]),
        "struct_high": float(cfg["data"]["structuring_high"]),
        "sim_days": int(cfg["data"]["simulation_days"]),
    }


_default_db_lock = Lock()


def _ensure_default_db() -> Path:
    """Return local SQLite DB if present, else hydrate a live real SQLite warehouse in /tmp."""
    p = _paths()
    if p["local_db"].exists():
        return p["local_db"]
    if _DEFAULT_TMP_DB.exists():
        return _DEFAULT_TMP_DB
    # The dashboard requests schema, triage and forensics concurrently.
    # Keep unfinished tables private until SQLite has closed the database.
    with _default_db_lock:
        if _DEFAULT_TMP_DB.exists():
            return _DEFAULT_TMP_DB
        with tempfile.TemporaryDirectory(dir=_TMP_DIR) as staging:
            pending = Path(staging) / "default.db"
            csv_text = build_default_warehouse_csv()
            ds, meta = ingest_csv_to_dataset(csv_text)
            analyze_dataset_live(
                ds,
                meta,
                reporting_threshold=p["reporting_threshold"],
                struct_low=p["struct_low"],
                struct_high=p["struct_high"],
                persist_db_path=pending,
            )
            try:
                os.link(pending, _DEFAULT_TMP_DB)
            except FileExistsError:
                # A separate worker published its copy first.
                pass
    return _DEFAULT_TMP_DB


def _resolve_db(dataset_id: str | None = None, csv_text: str | None = None) -> Path:
    if dataset_id:
        safe_id = "".join(ch for ch in dataset_id if ch.isalnum() or ch in ("_", "-"))
        target = _TMP_DIR / f"ds_{safe_id}.db"
        if target.exists():
            return target
        if csv_text:
            ds, meta = ingest_csv_to_dataset(csv_text)
            analyze_dataset_live(ds, meta, persist_db_path=target)
            return target
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{safe_id}' is not cached on this serverless instance. Re-upload or pass csv_text.",
        )
    return _ensure_default_db()


@app.get("/", response_class=HTMLResponse)
@app.get("/dashboard", response_class=HTMLResponse)
def root() -> FileResponse:
    return FileResponse(Path(__file__).with_name("workspace.html"), media_type="text/html", headers={
        "Cache-Control": "no-store",
        "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    })


@app.get("/workspace.js", include_in_schema=False)
def workspace_js() -> FileResponse:
    return FileResponse(Path(__file__).with_name("workspace.js"), media_type="text/javascript",
                        headers={"Cache-Control": "no-store"})


@app.get("/demo", response_class=HTMLResponse)
def demo() -> FileResponse:
    p = _paths()
    for candidate in (p["site"] / "index.html", p["reports"] / "dashboard.html"):
        if candidate.exists():
            return FileResponse(candidate, media_type="text/html")
    raise HTTPException(status_code=404, detail="Web console not found.")


@app.get("/health")
def health() -> dict[str, Any]:
    p = _paths()
    db_ok = p["local_db"].exists() or _DEFAULT_TMP_DB.exists()
    return {
        "status": "ok",
        "version": "3.2.0",
        "runtime": _RUNTIME_MODE,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "database_ready": db_ok,
        "reports_ready": (p["reports"] / "metrics.json").exists(),
        "live_upload_enabled": True,
        "live_sql_enabled": True,
        "batch_scoring_enabled": True,
        "forensics_enabled": True,
        "drift_monitor_enabled": True,
    }


@app.post("/api/v1/score")
def score_event(payload: TransactionScoreRequest) -> dict[str, Any]:
    """Score a single candidate transaction event in real time."""
    return score_transaction_event(payload)


@app.post("/api/v1/score/batch")
def score_batch(payload: BatchScoreRequest) -> dict[str, Any]:
    """Score up to 500 transaction events in one call and summarize tier counts."""
    try:
        return score_transaction_batch(payload.events)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/analyze")
def analyze_csv(payload: AnalyzeRequest) -> dict[str, Any]:
    """Ingest real transaction CSV text, persist to SQLite, run SQL + Graph + ML detection."""
    if len(payload.csv_text.encode("utf-8")) > MAX_CSV_BYTES:
        raise HTTPException(status_code=413, detail=f"CSV payload exceeds {MAX_CSV_BYTES // 1_000_000} MB limit.")
    try:
        dataset, meta = ingest_csv_to_dataset(payload.csv_text, mapping_override=payload.mapping)
        # Analyze first to obtain deterministic dataset_id, then persist SQLite for live SQL querying
        prelim_path = _TMP_DIR / f"pending_{uuid.uuid4().hex}.db"
        result = analyze_dataset_live(
            dataset=dataset,
            meta=meta,
            reporting_threshold=payload.reporting_threshold,
            persist_db_path=prelim_path,
        )
        final_path = _TMP_DIR / f"ds_{result['dataset_id']}.db"
        if prelim_path.exists():
            prelim_path.replace(final_path)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/sql")
def run_live_sql(payload: LiveSQLRequest) -> dict[str, Any]:
    """Execute a live read-only SELECT/WITH SQL query against SQLite."""
    p = _paths()
    db_path = _resolve_db(payload.dataset_id, payload.csv_text)
    conn = connect(db_path)
    try:
        params = {
            "max_day": 99999,
            "cutoff_ts": "2099-01-01T00:00:00Z",
            "reporting_threshold": p["reporting_threshold"],
            "struct_low": p["struct_low"],
            "struct_high": p["struct_high"],
        }
        res = execute_safe_sql(conn, payload.query, params=params, limit=payload.limit)
        res["database"] = payload.dataset_id or "default"
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except sqlite3.Error as exc:
        raise HTTPException(status_code=400, detail=f"SQLite error: {exc}") from exc
    finally:
        conn.close()


@app.post("/api/v1/sql/explain")
def explain_live_sql(payload: LiveSQLRequest) -> dict[str, Any]:
    """Inspect SQLite query execution plan for a read-only SELECT/WITH statement."""
    p = _paths()
    db_path = _resolve_db(payload.dataset_id, payload.csv_text)
    conn = connect(db_path)
    try:
        params = {
            "max_day": 99999,
            "cutoff_ts": "2099-01-01T00:00:00Z",
            "reporting_threshold": p["reporting_threshold"],
            "struct_low": p["struct_low"],
            "struct_high": p["struct_high"],
        }
        plan = explain_safe_sql(conn, payload.query, params=params)
        return {"database": payload.dataset_id or "default", "plan": plan}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except sqlite3.Error as exc:
        raise HTTPException(status_code=400, detail=f"SQLite error: {exc}") from exc
    finally:
        conn.close()


@app.get("/api/v1/drift")
def get_drift(dataset_id: str | None = Query(default=None)) -> dict[str, Any]:
    """Compute PSI distribution drift comparing an uploaded dataset against baseline amounts."""
    base_db = _ensure_default_db()
    target_db = _resolve_db(dataset_id)
    conn_b = connect(base_db)
    conn_t = connect(target_db)
    try:
        base_amts = pd.read_sql_query("SELECT amount FROM transactions", conn_b)["amount"].to_numpy(dtype=np.float64)
        curr_amts = pd.read_sql_query("SELECT amount FROM transactions", conn_t)["amount"].to_numpy(dtype=np.float64)
        drift = compute_psi_drift(base_amts, curr_amts)
        drift["database"] = dataset_id or "default"
        return drift
    finally:
        conn_b.close()
        conn_t.close()


@app.get("/api/v1/forensics")
def get_forensics(dataset_id: str | None = Query(default=None)) -> dict[str, Any]:
    """Compute live Benford's Law test, daily timeline, structuring histogram, and cycles from SQLite."""
    p = _paths()
    db_path = _resolve_db(dataset_id)
    conn = connect(db_path)
    try:
        tx_df = pd.read_sql_query(
            "SELECT src_account_id, dst_account_id, amount, timestamp, day_index FROM transactions",
            conn,
        )
        alerts_df = pd.read_sql_query("SELECT account_id, risk_score FROM fraud_alerts", conn)
        risk_map = dict(zip(alerts_df["account_id"].tolist(), alerts_df["risk_score"].astype(float).tolist()))
        benford = compute_benford_analysis(tx_df["amount"].to_numpy(dtype=np.float64))
        timeline = compute_daily_timeline(tx_df, risk_map)
        histogram = compute_amount_histogram(tx_df["amount"].to_numpy(dtype=np.float64), p["reporting_threshold"])

        edge_df = tx_df[tx_df["dst_account_id"].notna() & (tx_df["src_account_id"] != tx_df["dst_account_id"])]
        acc_ids = sorted(set(edge_df["src_account_id"].tolist()) | set(edge_df["dst_account_id"].tolist()))
        cycles_out: list[dict[str, Any]] = []
        if acc_ids:
            id_map = {a: i for i, a in enumerate(acc_ids)}
            r_idx = edge_df["src_account_id"].map(id_map).to_numpy(dtype=np.int32)
            c_idx = edge_df["dst_account_id"].map(id_map).to_numpy(dtype=np.int32)
            adj = sparse.coo_matrix((np.ones(len(edge_df)), (r_idx, c_idx)), shape=(len(acc_ids), len(acc_ids))).tocsr()
            raw_cycles = detect_directed_cycles(adj, acc_ids, min_length=3, max_length=5, max_cycles_per_start=10)
            cycles_out = summarize_detected_cycles(raw_cycles[:30], tx_df)
        return {
            "database": dataset_id or "default",
            "benford": benford,
            "daily_timeline": timeline,
            "amount_histogram": histogram,
            "cycles": cycles_out,
        }
    finally:
        conn.close()


def _ensure_triage_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS triage_decisions (
            dataset_key TEXT NOT NULL,
            account_id  TEXT NOT NULL,
            status      TEXT NOT NULL,
            note        TEXT NOT NULL DEFAULT '',
            updated_at  TEXT NOT NULL,
            PRIMARY KEY (dataset_key, account_id)
        )
        """
    )
    conn.commit()


@app.post("/api/v1/triage")
def save_triage_decision(payload: TriageDecisionRequest) -> dict[str, Any]:
    """Persist an investigator triage decision in the active SQLite warehouse."""
    db_path = _resolve_db(payload.dataset_id)
    conn = connect(db_path)
    try:
        _ensure_triage_table(conn)
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        key = payload.dataset_id or "default"
        conn.execute(
            """
            INSERT INTO triage_decisions (dataset_key, account_id, status, note, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(dataset_key, account_id) DO UPDATE SET
              status=excluded.status, note=excluded.note, updated_at=excluded.updated_at
            """,
            (key, payload.account_id, payload.status, payload.note, now_iso),
        )
        conn.commit()
        return {"dataset_id": key, "account_id": payload.account_id, "status": payload.status, "note": payload.note, "updated_at": now_iso}
    finally:
        conn.close()


@app.get("/api/v1/triage")
def list_triage_decisions(dataset_id: str | None = Query(default=None)) -> dict[str, Any]:
    """Retrieve investigator triage decisions for the active dataset."""
    db_path = _resolve_db(dataset_id)
    conn = connect(db_path)
    try:
        _ensure_triage_table(conn)
        key = dataset_id or "default"
        rows = conn.execute(
            "SELECT account_id, status, note, updated_at FROM triage_decisions WHERE dataset_key = ?",
            (key,),
        ).fetchall()
        return {"dataset_id": key, "decisions": {str(r[0]): {"status": str(r[1]), "note": str(r[2]), "updated_at": str(r[3])} for r in rows}}
    finally:
        conn.close()


@app.get("/api/v1/schema")
def get_schema(dataset_id: str | None = Query(default=None)) -> dict[str, Any]:
    """Inspect active SQLite tables, columns, and row counts."""
    db_path = _resolve_db(dataset_id)
    conn = connect(db_path)
    try:
        return {"database": dataset_id or "default", "objects": get_database_schema_summary(conn)}
    finally:
        conn.close()


@app.get("/api/v1/sample-csv", response_class=PlainTextResponse)
def download_sample_csv() -> PlainTextResponse:
    """Return a real-format AML transaction CSV ready to inspect, edit, or re-upload."""
    csv_text = build_default_warehouse_csv()
    return PlainTextResponse(
        content=csv_text,
        headers={"Content-Disposition": 'attachment; filename="fraudgraph_sample_transactions.csv"'},
    )


@app.get("/api/v1/summary")
def get_summary() -> dict[str, Any]:
    p = _paths()
    metrics_file = p["reports"] / "metrics.json"
    if not metrics_file.exists():
        raise HTTPException(status_code=404, detail="Pipeline outputs not found.")
    return json.loads(metrics_file.read_text(encoding="utf-8"))


@app.get("/api/v1/alerts")
def get_alerts(
    tier: str | None = Query(default=None),
    ring_id: str | None = Query(default=None),
    search: str | None = Query(default=None),
    dataset_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> list[dict[str, Any]]:
    db_path = _resolve_db(dataset_id)
    conn = connect(db_path)
    try:
        clauses = []
        params: list[Any] = []
        if tier:
            clauses.append("risk_tier = ?")
            params.append(tier.upper())
        if ring_id:
            clauses.append("detected_ring_id = ?")
            params.append(ring_id)
        if search:
            clauses.append("account_id LIKE ?")
            params.append(f"%{search.strip()}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM v_alert_queue {where} ORDER BY risk_score DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["reason_codes"] = json.loads(d.pop("reason_codes_json", "[]"))
            out.append(d)
        return out
    finally:
        conn.close()


@app.get("/api/v1/rings")
def get_rings() -> list[dict[str, Any]]:
    p = _paths()
    sar_file = p["reports"] / "sar_packets.json"
    if not sar_file.exists():
        raise HTTPException(status_code=404, detail="SAR packets not found.")
    return json.loads(sar_file.read_text(encoding="utf-8"))


@app.get("/api/v1/accounts/{account_id}")
def get_account_detail(account_id: str, dataset_id: str | None = Query(default=None)) -> dict[str, Any]:
    db_path = _resolve_db(dataset_id)
    conn = connect(db_path)
    try:
        alert = conn.execute("SELECT * FROM v_alert_queue WHERE account_id = ?", (account_id,)).fetchone()
        if not alert:
            raise HTTPException(status_code=404, detail=f"Account {account_id} not found.")
        txs = conn.execute(
            """
            SELECT tx_id, src_account_id, dst_account_id, merchant_id, device_id, amount, tx_type, timestamp, is_international
            FROM transactions
            WHERE src_account_id = ? OR dst_account_id = ?
            ORDER BY timestamp DESC
            LIMIT 40
            """,
            (account_id, account_id),
        ).fetchall()
        devices = conn.execute(
            """
            SELECT d.device_id, d.device_type, d.ip_prefix, d.country, d.is_emulator, l.login_count
            FROM account_device_links l
            JOIN devices d ON d.device_id = l.device_id
            WHERE l.account_id = ?
            """,
            (account_id,),
        ).fetchall()
        d = dict(alert)
        d["reason_codes"] = json.loads(d.pop("reason_codes_json", "[]"))
        return {"account": d, "recent_transactions": [dict(t) for t in txs], "devices": [dict(dev) for dev in devices]}
    finally:
        conn.close()


@app.get("/api/v1/sql-queries")
def list_sql_queries() -> dict[str, str]:
    """Return catalog of named analytical SQL queries."""
    return parse_named_queries()


@app.get("/api/v1/typologies/{name}")
def get_typology_query(
    name: str,
    dataset_id: str | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=200),
) -> dict[str, Any]:
    p = _paths()
    queries = parse_named_queries()
    if name not in queries:
        raise HTTPException(status_code=404, detail=f"Unknown typology query '{name}'. Available: {list(queries.keys())}")
    db_path = _resolve_db(dataset_id)
    conn = connect(db_path)
    try:
        params = {
            "max_day": 99999,
            "cutoff_ts": "2099-01-01T00:00:00Z",
            "reporting_threshold": p["reporting_threshold"],
            "struct_low": p["struct_low"],
            "struct_high": p["struct_high"],
        }
        rows = conn.execute(queries[name], params).fetchmany(limit)
        return {"typology": name, "count": len(rows), "rows": [dict(r) for r in rows]}
    finally:
        conn.close()


@app.get("/api/v1/export/alerts.csv")
def export_alerts_csv() -> FileResponse:
    p = _paths()
    csv_path = p["reports"] / "alerts.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="alerts.csv not found.")
    return FileResponse(csv_path, media_type="text/csv", filename="fraudgraph_alerts.csv")
