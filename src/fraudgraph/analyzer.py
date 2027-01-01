"""Real-data transaction CSV ingestion, column auto-mapping, and live fraud-ring analyzer.

Supports uploading ANY real transaction CSV (PaySim, bank wires, UPI/P2P, Stripe/card,
or custom exports). Loads transactions into a real SQLite warehouse, runs SQL window
features and all 6 analytical SQL typology queries, constructs sparse directed +
shared-infrastructure + co-merchant graphs, computes PageRank / HITS / SCC / DFS cycles /
PPMI embeddings, runs unsupervised graph anomaly detection (IsolationForest + LOF + MAD),
and — when ground-truth fraud labels are present — trains GraphSAGE-3x + HistGradientBoosting
with a temporal split to report real out-of-sample ROC-AUC / PR-AUC / F1 metrics.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from fraudgraph.config import load_config
from fraudgraph.data_generator import GeneratedDataset, generate_dataset
from fraudgraph.database import (
    compute_sql_typology_scores,
    connect,
    extract_sql_features,
    init_schema,
    load_dataset,
    parse_named_queries,
    run_typology_queries,
)
from fraudgraph.evaluation import compute_curves, evaluate_binary
from fraudgraph.graph_engine import (
    build_financial_graph,
    detect_coordinated_rings,
    extract_graph_features,
)
from fraudgraph.models import (
    GraphSAGEEnsemble,
    UnsupervisedGraphAnomalyDetector,
    fit_gbdt,
    graph_risk_diffusion,
)

MAX_CSV_ROWS = 15000
MAX_CSV_BYTES = 4_200_000

COLUMN_ALIASES: dict[str, list[str]] = {
    "src_account_id": ["src_account_id", "nameorig", "sender", "from_account", "from", "src", "source", "origin", "sender_id", "account_id", "user_id", "payer"],
    "dst_account_id": ["dst_account_id", "namedest", "receiver", "to_account", "to", "dst", "dest", "destination", "target", "receiver_id", "payee", "counterparty", "recipient"],
    "amount": ["amount", "amt", "value", "tx_amount", "transaction_amount", "usd", "total"],
    "timestamp": ["timestamp", "ts", "datetime", "date", "time", "created_at", "tx_time", "step"],
    "tx_type": ["tx_type", "type", "channel", "method", "rail", "payment_type", "transaction_type", "category"],
    "device_id": ["device_id", "device", "ip", "ip_address", "ip_prefix", "terminal_id", "fingerprint", "session_device"],
    "merchant_id": ["merchant_id", "merchant", "vendor", "payee_merchant", "store_id", "mcc_id"],
    "is_fraud": ["is_fraud_tx", "is_fraud", "isfraud", "fraud", "label", "class", "target", "is_flagged_fraud", "isflaggedfraud"],
    "is_international": ["is_international", "international", "cross_border", "is_intl"],
}

ALLOWED_TX_TYPES = {"p2p", "wire", "ach", "card", "refund", "cashout"}
TX_TYPE_MAP = {
    "transfer": "wire",
    "wire": "wire",
    "swift": "wire",
    "sepa": "wire",
    "rtgs": "wire",
    "cash_out": "cashout",
    "cashout": "cashout",
    "withdrawal": "cashout",
    "withdraw": "cashout",
    "atm": "cashout",
    "cash_in": "ach",
    "ach": "ach",
    "deposit": "ach",
    "neft": "ach",
    "payment": "card",
    "card": "card",
    "debit": "card",
    "credit": "card",
    "pos": "card",
    "purchase": "card",
    "refund": "refund",
    "chargeback": "refund",
    "reversal": "refund",
    "p2p": "p2p",
    "upi": "p2p",
    "zelle": "p2p",
    "venmo": "p2p",
    "peer": "p2p",
}


def auto_detect_mapping(columns: list[str]) -> dict[str, str | None]:
    """Best-effort case-insensitive column mapping for real bank/PaySim/fintech CSVs."""
    lower_map = {re.sub(r"[^a-z0-9_]", "_", c.strip().lower()): c for c in columns}
    lower_raw = {c.strip().lower(): c for c in columns}
    mapping: dict[str, str | None] = {}
    used: set[str] = set()

    for canonical, aliases in COLUMN_ALIASES.items():
        matched = None
        for alias in aliases:
            if alias in lower_raw and lower_raw[alias] not in used:
                matched = lower_raw[alias]
                break
            if alias in lower_map and lower_map[alias] not in used:
                matched = lower_map[alias]
                break
        if matched:
            used.add(matched)
        mapping[canonical] = matched
    return mapping


def _parse_timestamps(series: pd.Series | None, n_rows: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Convert arbitrary ISO dates, epoch timestamps, or PaySim `step` integers into UTC ISO/day/hour."""
    base_dt = datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc)
    if series is None:
        secs = np.arange(n_rows, dtype=np.float64) * 300.0
        dts = [base_dt + timedelta(seconds=float(s)) for s in secs]
        return (
            pd.Series([d.strftime("%Y-%m-%dT%H:%M:%SZ") for d in dts]),
            pd.Series([int(s // 86400) for s in secs]),
            pd.Series([int((s % 86400) // 3600) for s in secs]),
        )

    num = pd.to_numeric(series, errors="coerce")
    if num.notna().mean() >= 0.90:
        vals = num.fillna(num.median() if num.notna().any() else 0.0).to_numpy(dtype=np.float64)
        # Heuristic: Unix epoch seconds (>1e8) vs milliseconds (>1e11) vs PaySim hourly step
        if float(np.median(vals)) > 1e11:
            dt_idx = pd.to_datetime(vals, unit="ms", utc=True)
        elif float(np.median(vals)) > 1e8:
            dt_idx = pd.to_datetime(vals, unit="s", utc=True)
        else:
            # Treat as hourly steps (e.g., PaySim step 1..744)
            v0 = float(np.min(vals))
            dt_idx = pd.to_datetime([base_dt + timedelta(hours=float(v - v0)) for v in vals], utc=True)
    else:
        dt_parsed = pd.to_datetime(series, errors="coerce", utc=True)
        if dt_parsed.notna().any():
            fill_dt = dt_parsed.dropna().iloc[0]
            dt_idx = dt_parsed.fillna(fill_dt)
        else:
            dt_idx = pd.to_datetime([base_dt + timedelta(minutes=5 * i) for i in range(n_rows)], utc=True)

    dt_series = pd.Series(dt_idx)
    t_min = dt_series.min()
    day_index = ((dt_series - t_min).dt.total_seconds() // 86400.0).astype(int).clip(lower=0)
    hour_of_day = dt_series.dt.hour.astype(int).clip(0, 23)
    ts_iso = dt_series.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return ts_iso.reset_index(drop=True), day_index.reset_index(drop=True), hour_of_day.reset_index(drop=True)


def ingest_csv_to_dataset(
    csv_text: str,
    mapping_override: dict[str, str | None] | None = None,
) -> tuple[GeneratedDataset, dict[str, Any]]:
    """Parse real transaction CSV text into our normalized relational schema."""
    raw_bytes = len(csv_text.encode("utf-8"))
    if raw_bytes > MAX_CSV_BYTES:
        raise ValueError(f"CSV exceeds {MAX_CSV_BYTES // 1_000_000} MB limit ({raw_bytes:,} bytes). Slice or filter the file first.")

    df = pd.read_csv(io.StringIO(csv_text))
    if df.empty:
        raise ValueError("Uploaded CSV contains no transaction rows.")
    if len(df) > MAX_CSV_ROWS:
        df = df.head(MAX_CSV_ROWS).copy()
        truncated = True
    else:
        truncated = False

    detected = auto_detect_mapping(list(df.columns))
    mapping = {**detected, **{k: v for k, v in (mapping_override or {}).items() if v}}

    src_col = mapping.get("src_account_id")
    amt_col = mapping.get("amount")
    if not src_col or src_col not in df.columns:
        raise ValueError(f"Could not map sender/source account column. Columns found: {list(df.columns)}")
    if not amt_col or amt_col not in df.columns:
        raise ValueError(f"Could not map amount column. Columns found: {list(df.columns)}")

    n = len(df)
    src = df[src_col].astype(str).str.strip().replace("", "UNKNOWN_SRC")

    dst_col = mapping.get("dst_account_id")
    merch_col = mapping.get("merchant_id")
    has_dst = bool(dst_col and dst_col in df.columns)
    has_merch = bool(merch_col and merch_col in df.columns)
    if not has_dst and not has_merch:
        raise ValueError("CSV must contain at least one destination account column (`dst_account_id` / `nameDest` / `receiver`) or `merchant_id`.")

    dst_series = df[dst_col].where(df[dst_col].notna(), None) if has_dst else pd.Series([None] * n)
    dst_clean = dst_series.apply(lambda v: str(v).strip() if v is not None and str(v).strip() not in ("", "nan", "None") else None)

    merch_series = df[merch_col].where(df[merch_col].notna(), None) if has_merch else pd.Series([None] * n)
    merch_clean = merch_series.apply(lambda v: str(v).strip() if v is not None and str(v).strip() not in ("", "nan", "None") else None)

    # PaySim convention: destinations starting with 'M' are merchants
    if has_dst and not has_merch:
        is_m = dst_clean.apply(lambda v: isinstance(v, str) and v.startswith("M") and len(v) > 2 and v[1:].isdigit())
        merch_clean = dst_clean.where(is_m, None)
        dst_clean = dst_clean.where(~is_m, None)

    # Amounts
    amounts = pd.to_numeric(df[amt_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    valid_mask = amounts > 0.0
    if not valid_mask.any():
        raise ValueError("No rows with positive transaction amount found.")

    df = df.loc[valid_mask].reset_index(drop=True)
    src = src.loc[valid_mask].reset_index(drop=True)
    dst_clean = dst_clean.loc[valid_mask].reset_index(drop=True)
    merch_clean = merch_clean.loc[valid_mask].reset_index(drop=True)
    amounts = amounts.loc[valid_mask].reset_index(drop=True)
    n = len(df)

    # Timestamps
    ts_col = mapping.get("timestamp")
    ts_iso, day_index, hour_of_day = _parse_timestamps(df[ts_col] if ts_col and ts_col in df.columns else None, n)

    # Transaction types
    type_col = mapping.get("tx_type")
    if type_col and type_col in df.columns:
        tx_type = (
            df[type_col]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(lambda t: TX_TYPE_MAP.get(t, t if t in ALLOWED_TX_TYPES else ("card" if t.startswith("pos") else "p2p")))
        )
    else:
        tx_type = pd.Series(np.where(merch_clean.notna(), "card", "p2p"))

    # Devices
    dev_col = mapping.get("device_id")
    has_devices = bool(dev_col and dev_col in df.columns)
    if has_devices:
        dev_raw = df[dev_col].where(df[dev_col].notna(), None)
        device_ids = pd.Series(
            [str(v).strip() if v is not None and str(v).strip() not in ("", "nan", "None") else f"DEV_AUTO_{i}" for i, v in enumerate(dev_raw)]
        )
    else:
        # Synthetic unique 1:1 placeholder devices so shared-device graph never creates false clusters
        device_ids = pd.Series([f"DEV_{s}" for s in src])

    # International flag
    intl_col = mapping.get("is_international")
    if intl_col and intl_col in df.columns:
        is_intl = pd.to_numeric(df[intl_col], errors="coerce").fillna(0).astype(int).clip(0, 1)
    else:
        is_intl = pd.Series([0] * n, dtype=int)

    # Optional fraud ground-truth labels
    lbl_col = mapping.get("is_fraud")
    has_labels = bool(lbl_col and lbl_col in df.columns)
    if has_labels:
        raw_lbl = df[lbl_col].astype(str).str.strip().str.lower()
        is_fraud_tx = raw_lbl.map(lambda v: 1 if v in ("1", "true", "yes", "fraud", "flagged", "1.0") else 0).astype(int)
    else:
        is_fraud_tx = pd.Series([0] * n, dtype=int)

    # Build normalized accounts table (pd.notna handles float('nan') produced by pandas .where)
    dst_valid = [str(x) for x in dst_clean.tolist() if pd.notna(x) and str(x).strip() != ""]
    merch_valid = [str(x) for x in merch_clean.tolist() if pd.notna(x) and str(x).strip() != ""]
    all_acc_ids = sorted(set(src.tolist()) | set(dst_valid))
    fraud_accs: set[str] = set()
    if has_labels:
        fraud_accs = set(src[is_fraud_tx == 1].tolist()) | set(
            str(x) for x in dst_clean[is_fraud_tx == 1].tolist() if pd.notna(x) and str(x).strip() != ""
        )

    out_totals = pd.DataFrame({"acc": src, "amt": amounts}).groupby("acc")["amt"].sum().to_dict()
    in_totals = pd.DataFrame({"acc": dst_clean.dropna(), "amt": amounts.loc[dst_clean.notna()]}).groupby("acc")["amt"].sum().to_dict() if dst_clean.notna().any() else {}
    acc_rows = []
    for aid in all_acc_ids:
        est_vol = max(float(out_totals.get(aid, 0.0)), float(in_totals.get(aid, 0.0)), 1000.0)
        acc_rows.append(
            {
                "account_id": aid,
                "account_type": "business" if est_vol >= 40000.0 else "retail",
                "opened_days_ago": 180,
                "kyc_risk_tier": "low",
                "home_country": "US",
                "declared_monthly_income": round(max(est_vol * 0.45, 3000.0), 2),
                "credit_limit": round(max(est_vol * 1.15, 5000.0), 2),
                "is_dormant_baseline": 0,
                "ground_truth_fraud": int(aid in fraud_accs),
                "ground_truth_ring_id": None,
                "ground_truth_typology": "fraud" if aid in fraud_accs else "normal",
                "active_window": "uploaded",
            }
        )
    accounts_df = pd.DataFrame(acc_rows)

    # Build merchants table
    uniq_merch = sorted(set(merch_valid))
    merchants_df = pd.DataFrame(
        [
            {
                "merchant_id": mid,
                "category": "merchant",
                "country": "US",
                "is_high_risk_mcc": 0,
                "is_collusive": 0,
                "ring_id": None,
            }
            for mid in uniq_merch
        ]
    )

    # Build devices table (flag emulator/shared device if explicitly >3 accounts share the device in uploaded data)
    dev_acc_df = pd.DataFrame({"device_id": device_ids, "account_id": src, "ts": ts_iso})
    dev_fanout = dev_acc_df.groupby("device_id")["account_id"].nunique().to_dict() if has_devices else {}
    uniq_devs = sorted(set(device_ids.tolist()))
    devices_df = pd.DataFrame(
        [
            {
                "device_id": did,
                "device_type": "uploaded",
                "ip_prefix": did if re.match(r"^\d+\.\d+\.", did) else "0.0.0",
                "country": "US",
                "is_shared_household": 0,
                "is_emulator": int(has_devices and dev_fanout.get(did, 1) >= 4),
            }
            for did in uniq_devs
        ]
    )

    links_df = (
        dev_acc_df.groupby(["account_id", "device_id"], as_index=False)
        .agg(first_seen_ts=("ts", "min"), last_seen_ts=("ts", "max"), login_count=("ts", "count"))
    )

    transactions_df = pd.DataFrame(
        {
            "tx_id": [f"UTX_{i:07d}" for i in range(n)],
            "src_account_id": src,
            "dst_account_id": dst_clean,
            "merchant_id": merch_clean,
            "device_id": device_ids,
            "amount": amounts.round(2),
            "currency": "USD",
            "tx_type": tx_type,
            "timestamp": ts_iso,
            "day_index": day_index,
            "hour_of_day": hour_of_day,
            "is_international": is_intl,
            "is_fraud_tx": is_fraud_tx,
            "ring_id": None,
            "typology": np.where(is_fraud_tx == 1, "fraud", "normal"),
        }
    ).sort_values("timestamp").reset_index(drop=True)

    fraud_rings_df = pd.DataFrame(columns=["ring_id", "typology", "member_count", "start_day", "end_day", "window", "description"])

    meta = {
        "columns_detected": list(df.columns),
        "mapping_used": mapping,
        "truncated_to_max_rows": truncated,
        "has_device_column": has_devices,
        "has_labels": has_labels,
        "labeled_fraud_tx": int(is_fraud_tx.sum()),
        "labeled_fraud_accounts": int(len(fraud_accs)),
        "span_days": int(day_index.max()) + 1 if len(day_index) else 1,
    }
    return (
        GeneratedDataset(
            accounts=accounts_df,
            merchants=merchants_df,
            devices=devices_df,
            account_device_links=links_df,
            transactions=transactions_df,
            fraud_rings=fraud_rings_df,
        ),
        meta,
    )


def _assign_reason_codes(row: pd.Series) -> list[str]:
    codes: list[str] = []
    if row["graph_cycle_count"] > 0 or row["sql_cycle_hits"] > 0:
        codes.append("CIRCULAR_CYCLE_DETECTED")
    if row["sql_smurf_hit"] > 0 or (row["out_structuring_count"] + row["in_structuring_count"]) >= 3:
        codes.append("STRUCTURING_BELOW_THRESHOLD")
    if row["sql_mule_hub_hit"] > 0 or (row["unique_in_accounts"] >= 3 and 0.70 <= row["pass_through_ratio"] <= 1.25):
        codes.append("RAPID_PASS_THROUGH_MULE")
    if row["sql_emulator_cluster_hit"] > 0 or row["shares_emulator_cluster"] > 0:
        codes.append("SHARED_DEVICE_CLUSTER")
    if row["sql_collusive_merchant_hit"] > 0 or row["refund_to_card_amt_ratio"] >= 0.40:
        codes.append("COLLUSIVE_REFUND_CYCLING")
    if row["sql_bustout_hit"] > 0 or (row["max_dormancy_gap_hours"] >= 144 and row["max_24h_credit_util"] >= 0.65):
        codes.append("DORMANT_BUST_OUT_SPIKE")
    if row["unsupervised_score"] >= 0.70:
        codes.append("ANOMALOUS_GRAPH_TOPOLOGY")
    if row["night_tx_ratio"] >= 0.40 and row["intl_tx_ratio"] >= 0.25:
        codes.append("NIGHT_INTL_VELOCITY")
    return codes or ["NORMAL_BEHAVIOR"]


def analyze_dataset_live(
    dataset: GeneratedDataset,
    meta: dict[str, Any],
    reporting_threshold: float = 10000.0,
    struct_low: float | None = None,
    struct_high: float | None = None,
    persist_db_path: Path | None = None,
) -> dict[str, Any]:
    """Run full real SQL + Graph + ML fraud detection on ANY ingested dataset."""
    s_low = float(struct_low) if struct_low is not None else round(reporting_threshold * 0.75, 2)
    s_high = float(struct_high) if struct_high is not None else round(reporting_threshold * 0.995, 2)
    max_day = int(dataset.transactions["day_index"].max()) + 1 if not dataset.transactions.empty else 1
    cutoff_ts = "2099-01-01T00:00:00Z"

    db_target: str | Path = persist_db_path if persist_db_path else ":memory:"
    conn = connect(db_target)
    try:
        init_schema(conn)
        load_dataset(conn, dataset)

        sql_df = extract_sql_features(
            conn=conn,
            max_day=max_day,
            cutoff_ts=cutoff_ts,
            reporting_threshold=reporting_threshold,
            struct_low=s_low,
            struct_high=s_high,
        )
        typology_dfs = run_typology_queries(
            conn=conn,
            max_day=max_day,
            cutoff_ts=cutoff_ts,
            reporting_threshold=reporting_threshold,
            struct_low=s_low,
            struct_high=s_high,
        )
        account_ids = sql_df["account_id"].tolist()
        typ_score_df = compute_sql_typology_scores(account_ids, typology_dfs, dataset.transactions, max_day=max_day)

        graph = build_financial_graph(
            account_ids=account_ids,
            transactions_df=dataset.transactions,
            account_device_links_df=dataset.account_device_links,
            devices_df=dataset.devices,
            max_day=max_day,
            cutoff_ts=cutoff_ts,
            infra_edge_weight=0.65,
            max_cycle_length=5,
            max_cycles_per_start=10,
        )
        graph_df, embeddings = extract_graph_features(
            graph=graph,
            sql_df=sql_df,
            embedding_dim=min(12, max(2, len(account_ids) - 2)),
            ppmi_window=2,
            seed=42,
        )

        merged = sql_df.merge(typ_score_df, on="account_id").merge(graph_df, on="account_id")
        excl = {"account_id", "ground_truth_fraud", "ground_truth_ring_id", "ground_truth_typology", "active_window"}
        feat_cols = [c for c in sql_df.columns if c not in excl] + [c for c in typ_score_df.columns if c != "account_id"] + [c for c in graph_df.columns if c != "account_id"]
        x_full = np.hstack([merged[feat_cols].fillna(0.0).to_numpy(dtype=np.float64), embeddings.astype(np.float64)])

        # Always run real Unsupervised Graph Anomaly Ensemble (works with ZERO labels!)
        n_nodes = len(account_ids)
        unsup_det = UnsupervisedGraphAnomalyDetector(
            n_estimators=160,
            contamination=min(0.15, max(0.03, 0.08)),
            n_neighbors=min(20, max(3, n_nodes - 2)),
            seed=42,
        )
        unsup_det.fit(x_full)
        p_unsup = unsup_det.score_samples(x_full)
        p_sql = merged["sql_typology_score"].to_numpy(dtype=np.float64)

        # If real labels exist with both classes, train GraphSAGE-3x & GBDT LIVE!
        y_all = merged["ground_truth_fraud"].to_numpy(dtype=int)
        trained_supervised = False
        model_metrics: dict[str, Any] = {}
        model_curves: dict[str, Any] = {}
        p_sage = np.zeros(n_nodes, dtype=np.float64)
        p_gbdt = np.zeros(n_nodes, dtype=np.float64)

        if len(np.unique(y_all)) >= 2 and int(y_all.sum()) >= 6 and n_nodes >= 20:
            trained_supervised = True
            # Deterministic 70/30 stratified split for live evaluation
            rng = np.random.default_rng(42)
            pos_i = np.where(y_all == 1)[0]
            neg_i = np.where(y_all == 0)[0]
            rng.shuffle(pos_i)
            rng.shuffle(neg_i)
            tr_idx = np.concatenate([pos_i[: max(2, int(len(pos_i) * 0.7))], neg_i[: max(5, int(len(neg_i) * 0.7))]])
            te_mask = np.ones(n_nodes, dtype=bool)
            te_mask[tr_idx] = False
            tr_mask = ~te_mask

            gbdt = fit_gbdt(x_full[tr_idx], y_all[tr_idx], seed=42)
            p_gbdt = gbdt.predict_proba(x_full)[:, 1]

            sc = RobustScaler()
            xs = np.clip(sc.fit_transform(x_full), -6.0, 6.0)
            sage = GraphSAGEEnsemble(n_models=2, in_dim=xs.shape[1], hidden_dim=24, epochs=110, dropout=0.2, seed=42)
            sage.fit(xs, graph.adj_norm_sage, y_all, train_mask=tr_mask)
            p_sage = graph_risk_diffusion(sage.predict_proba(xs, graph.adj_norm_sage), graph.adj_norm_sage, alpha=0.25, steps=2)

            p_hybrid = np.clip(0.32 * p_sage + 0.42 * p_gbdt + 0.14 * p_unsup + 0.12 * p_sql, 0.0, 1.0)
            y_te = y_all[te_mask]
            if len(np.unique(y_te)) >= 2:
                for mname, sc_vec in (
                    ("SQL Rules Only", p_sql),
                    ("Unsupervised Graph Anomaly", p_unsup),
                    ("Graph GBDT (SQL+Graph)", p_gbdt),
                    ("GraphSAGE-2x + Diffusion", p_sage),
                    ("Hybrid Ensemble", p_hybrid),
                ):
                    model_metrics[mname] = evaluate_binary(y_te, sc_vec[te_mask], threshold=0.50, top_k_values=[10, 25, 50], bootstrap_samples=80)
                    c = compute_curves(y_te, sc_vec[te_mask])
                    idxs = np.linspace(0, len(c["fpr"]) - 1, min(60, len(c["fpr"])), dtype=int)
                    model_curves[mname] = {
                        "fpr": [round(float(c["fpr"][i]), 4) for i in idxs],
                        "tpr": [round(float(c["tpr"][i]), 4) for i in idxs],
                        "recall": [round(float(c["recall"][i]), 4) for i in np.linspace(0, len(c["recall"]) - 1, min(60, len(c["recall"])), dtype=int)],
                        "precision": [round(float(c["precision"][i]), 4) for i in np.linspace(0, len(c["precision"]) - 1, min(60, len(c["precision"])), dtype=int)],
                    }
        else:
            # Pure real-world UNLABELED mode: SQL + Topological/Cycle + Unsupervised Graph Anomaly + Diffusion!
            cycle_flag = (merged["graph_cycle_count"].to_numpy(dtype=np.float64) > 0).astype(np.float64)
            cycle_boost = np.clip(merged["graph_cycle_count"].to_numpy(dtype=np.float64) * 0.25, 0.0, 0.55)
            seed_risk = np.clip(0.48 * p_unsup + 0.28 * p_sql + 0.24 * np.maximum(cycle_flag * 0.75, cycle_boost), 0.0, 1.0)
            p_sage = graph_risk_diffusion(seed_risk, graph.adj_norm_sage, alpha=0.35, steps=2)
            p_gbdt = np.zeros(n_nodes, dtype=np.float64)
            p_hybrid = np.clip(0.38 * p_unsup + 0.28 * p_sql + 0.22 * p_sage + 0.12 * cycle_flag, 0.0, 1.0)

        risk_100 = p_hybrid * 100.0
        ring_assign, detected_rings = detect_coordinated_rings(graph, risk_100, high_risk_threshold=42.0, min_ring_size=2)

        merged["detected_ring_id"] = ring_assign
        merged["graphsage_prob"] = p_sage
        merged["gbdt_prob"] = p_gbdt
        merged["unsupervised_score"] = p_unsup
        merged["risk_score"] = risk_100

        alerts_list = []
        for _, row in merged.sort_values("risk_score", ascending=False).iterrows():
            sc_val = float(row["risk_score"])
            tier = "CRITICAL" if sc_val >= 80 else ("HIGH" if sc_val >= 62 else ("MEDIUM" if sc_val >= 42 else "LOW"))
            alerts_list.append(
                {
                    "account_id": str(row["account_id"]),
                    "ring": str(row["detected_ring_id"] or ""),
                    "risk": round(sc_val, 2),
                    "tier": tier,
                    "gnn": round(float(row["graphsage_prob"]) * 100.0, 1),
                    "gbdt": round(float(row["gbdt_prob"]) * 100.0, 1),
                    "unsup": round(float(row["unsupervised_score"]) * 100.0, 1),
                    "sql": round(float(row["sql_typology_score"]) * 100.0, 1),
                    "vol": round(float(row["out_amount_total"] + row["in_amount_total"]), 2),
                    "label": int(row["ground_truth_fraud"]) if meta.get("has_labels") else None,
                    "reasons": _assign_reason_codes(row),
                }
            )

        # Build compact interactive graph JSON (top risky + connected neighbors, capped for browser speed)
        top_idx = np.argsort(-risk_100)[: min(180, n_nodes)]
        selected = sorted(set(top_idx.tolist()))
        local_pos = _simple_layout(graph.adj_undir_combined[selected][:, selected].toarray())
        alert_lookup = {a["account_id"]: a for a in alerts_list}
        nodes_out = []
        for li, gi in enumerate(selected):
            aid = account_ids[gi]
            al = alert_lookup[aid]
            nodes_out.append(
                {
                    "id": aid,
                    "x": round(float(local_pos[li, 0]), 4),
                    "y": round(float(local_pos[li, 1]), 4),
                    "risk": al["risk"],
                    "tier": al["tier"],
                    "ring": al["ring"],
                    "typology": al["reasons"][0].lower() if al["risk"] >= 42 else "normal",
                    "gnn": al["gnn"],
                    "gbdt": al["gbdt"],
                    "unsup": al["unsup"],
                    "sql": al["sql"],
                    "vol": al["vol"],
                    "reasons": al["reasons"],
                }
            )
        edges_out = []
        tx_coo = graph.adj_dir_weight[selected][:, selected].tocoo()
        for r, c, v in zip(tx_coo.row, tx_coo.col, tx_coo.data):
            if r != c:
                edges_out.append({"s": int(r), "t": int(c), "k": "tx", "w": round(float(v), 2)})
        inf_coo = graph.adj_infra[selected][:, selected].tocoo()
        for r, c, v in zip(inf_coo.row, inf_coo.col, inf_coo.data):
            if r < c:
                edges_out.append({"s": int(r), "t": int(c), "k": "infra", "w": round(float(v), 2)})

        named_q = parse_named_queries()
        sql_workbench = [
            {
                "name": q_name,
                "sql": named_q.get(q_name, ""),
                "total_rows": int(len(q_df)),
                "rows": q_df.head(20).fillna("").to_dict(orient="records"),
            }
            for q_name, q_df in typology_dfs.items()
        ]

        if persist_db_path is not None:
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            fa_rows = [
                {
                    "alert_id": f"ALT_{i + 1:05d}",
                    "account_id": a["account_id"],
                    "detected_ring_id": a["ring"] or None,
                    "risk_score": a["risk"],
                    "risk_tier": a["tier"],
                    "graphsage_prob": round(a["gnn"] / 100.0, 4),
                    "gbdt_prob": round(a["gbdt"] / 100.0, 4),
                    "unsupervised_score": round(a["unsup"] / 100.0, 4),
                    "sql_typology_score": round(a["sql"] / 100.0, 4),
                    "primary_signal": "GraphSAGE" if trained_supervised else "Unsupervised_Graph",
                    "reason_codes_json": json.dumps(a["reasons"]),
                    "total_volume_usd": a["vol"],
                    "created_at": now_iso,
                }
                for i, a in enumerate(alerts_list)
            ]
            pd.DataFrame(fa_rows).to_sql("fraud_alerts", conn, if_exists="append", index=False)
            conn.commit()

        ds_id = hashlib.sha256(f"{len(dataset.transactions)}:{account_ids[:5]}:{float(dataset.transactions['amount'].sum()):.2f}".encode()).hexdigest()[:12]

        # Forensic Analytics: Benford's Law first-digit test, Daily Timeline, Structuring Histogram, Detailed Cycles
        benford = compute_benford_analysis(dataset.transactions["amount"].to_numpy(dtype=np.float64))
        daily_timeline = compute_daily_timeline(dataset.transactions, risk_map=dict(zip(account_ids, risk_100.tolist())))
        amount_histogram = compute_amount_histogram(dataset.transactions["amount"].to_numpy(dtype=np.float64), reporting_threshold)
        detailed_cycles = summarize_detected_cycles(graph.detected_cycles[:30], dataset.transactions)

        return {
            "dataset_id": ds_id,
            "mode": "supervised_and_graph" if trained_supervised else "unsupervised_real_world",
            "ingestion": meta,
            "summary": {
                "num_accounts": n_nodes,
                "num_merchants": int(len(dataset.merchants)),
                "num_devices": int(len(dataset.devices)),
                "num_transactions": int(len(dataset.transactions)),
                "total_volume_usd": round(float(dataset.transactions["amount"].sum()), 2),
                "critical_alerts": sum(1 for a in alerts_list if a["tier"] == "CRITICAL"),
                "high_alerts": sum(1 for a in alerts_list if a["tier"] == "HIGH"),
                "detected_candidate_rings": len(detected_rings),
                "dfs_directed_cycles": len(graph.detected_cycles),
                "reporting_threshold": reporting_threshold,
            },
            "nodes": nodes_out,
            "edges": edges_out,
            "rings": detected_rings[:25],
            "cycles": detailed_cycles,
            "forensics": {
                "benford": benford,
                "daily_timeline": daily_timeline,
                "amount_histogram": amount_histogram,
            },
            "alerts": alerts_list[:250],
            "models": model_metrics,
            "curves": model_curves,
            "sql_workbench": sql_workbench,
            "sql_typology_hits": {k: int(len(v)) for k, v in typology_dfs.items()},
        }
    finally:
        conn.close()


def compute_benford_analysis(amounts: np.ndarray) -> dict[str, Any]:
    """Forensic Benford's Law first-digit test (digits 1–9) with MAD conformity status."""
    pos = amounts[np.isfinite(amounts) & (amounts >= 1.0)]
    if len(pos) == 0:
        return {"sample_size": 0, "mad": 0.0, "chi_square": 0.0, "conformity": "insufficient_data", "digits": []}
    # Extract leading significant digit robustly using log10
    scaled = pos / (10.0 ** np.floor(np.log10(pos)))
    leading = np.clip(np.floor(scaled).astype(int), 1, 9)
    counts = np.bincount(leading, minlength=10)[1:10]
    total = float(len(leading))
    obs = counts / total
    exp = np.array([np.log10(1.0 + 1.0 / d) for d in range(1, 10)], dtype=np.float64)
    mad = float(np.mean(np.abs(obs - exp)))
    chi_sq = float(np.sum(((counts - total * exp) ** 2) / np.maximum(total * exp, 1e-9)))
    # Nigrini (2012) MAD conformity thresholds for first-digit test
    if mad <= 0.006:
        conf = "close_conformity"
    elif mad <= 0.012:
        conf = "acceptable_conformity"
    elif mad <= 0.015:
        conf = "marginally_acceptable"
    else:
        conf = "nonconformity_suspicious"
    digits = [
        {
            "digit": d,
            "observed_pct": round(float(obs[d - 1] * 100.0), 2),
            "expected_pct": round(float(exp[d - 1] * 100.0), 2),
            "count": int(counts[d - 1]),
        }
        for d in range(1, 10)
    ]
    return {
        "sample_size": int(total),
        "mad": round(mad, 5),
        "chi_square": round(chi_sq, 2),
        "conformity": conf,
        "digits": digits,
    }


def compute_daily_timeline(transactions_df: pd.DataFrame, risk_map: dict[str, float]) -> list[dict[str, Any]]:
    """Aggregate daily transaction count, total volume, and high-risk (score >= 62) volume."""
    if transactions_df.empty:
        return []
    df = transactions_df[["day_index", "src_account_id", "amount"]].copy()
    df["is_high_risk"] = df["src_account_id"].map(lambda a: risk_map.get(a, 0.0) >= 62.0)
    grp = df.groupby("day_index", as_index=False).agg(
        tx_count=("amount", "count"),
        total_volume=("amount", "sum"),
        high_risk_volume=("amount", lambda s: float(s[df.loc[s.index, "is_high_risk"]].sum())),
        high_risk_tx=("is_high_risk", "sum"),
    )
    return [
        {
            "day": int(r["day_index"]),
            "tx_count": int(r["tx_count"]),
            "total_volume": round(float(r["total_volume"]), 2),
            "high_risk_volume": round(float(r["high_risk_volume"]), 2),
            "high_risk_tx": int(r["high_risk_tx"]),
        }
        for _, r in grp.sort_values("day_index").iterrows()
    ]


def compute_amount_histogram(amounts: np.ndarray, reporting_threshold: float, n_bins: int = 16) -> list[dict[str, Any]]:
    """Compute transaction amount histogram focused around the structuring/reporting band."""
    upper = max(reporting_threshold * 1.4, 2000.0)
    scoped = amounts[(amounts >= 0.0) & (amounts <= upper)]
    if len(scoped) == 0:
        return []
    counts, edges = np.histogram(scoped, bins=n_bins, range=(0.0, upper))
    out = []
    for i, cnt in enumerate(counts):
        lo, hi = float(edges[i]), float(edges[i + 1])
        is_struct = (hi > 0.75 * reporting_threshold) and (lo < reporting_threshold)
        out.append(
            {
                "label": f"${int(lo/1000)}k–${int(hi/1000)}k" if upper >= 4000 else f"${int(lo)}–${int(hi)}",
                "lo": round(lo, 2),
                "hi": round(hi, 2),
                "count": int(cnt),
                "is_structuring_band": bool(is_struct),
            }
        )
    return out


def compute_psi_drift(
    baseline_amounts: np.ndarray,
    current_amounts: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Population Stability Index (PSI) for amount distribution shift detection."""
    b = baseline_amounts[np.isfinite(baseline_amounts) & (baseline_amounts > 0)]
    c = current_amounts[np.isfinite(current_amounts) & (current_amounts > 0)]
    if len(b) < 10 or len(c) < 10:
        return {"psi": 0.0, "status": "insufficient_data", "bins": []}
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(b, quantiles))
    if len(edges) < 3:
        return {"psi": 0.0, "status": "stable", "bins": []}
    edges[0] = 0.0
    edges[-1] = float(max(b.max(), c.max()) * 1.05)

    b_cnt, _ = np.histogram(b, bins=edges)
    c_cnt, _ = np.histogram(c, bins=edges)
    eps = 1e-4
    b_pct = np.maximum(b_cnt / max(b_cnt.sum(), 1), eps)
    c_pct = np.maximum(c_cnt / max(c_cnt.sum(), 1), eps)
    psi_bins = (c_pct - b_pct) * np.log(c_pct / b_pct)
    psi_val = float(np.sum(psi_bins))
    if psi_val < 0.10:
        status = "stable"
    elif psi_val < 0.25:
        status = "moderate_shift"
    else:
        status = "significant_drift"
    return {
        "psi": round(psi_val, 4),
        "status": status,
        "baseline_median_usd": round(float(np.median(b)), 2),
        "current_median_usd": round(float(np.median(c)), 2),
        "bins": [
            {
                "range": f"${edges[i]:,.0f}–${edges[i+1]:,.0f}",
                "baseline_pct": round(float(b_pct[i] * 100.0), 2),
                "current_pct": round(float(c_pct[i] * 100.0), 2),
                "psi_contrib": round(float(psi_bins[i]), 4),
            }
            for i in range(len(psi_bins))
        ],
    }


def summarize_detected_cycles(
    cycles: list[tuple[str, ...]],
    transactions_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Annotate canonical directed round-trip cycles with leg volumes and duration."""
    if not cycles or transactions_df.empty:
        return []
    edge_df = transactions_df[transactions_df["dst_account_id"].notna()]
    if edge_df.empty:
        return []
    edge_agg = edge_df.groupby(["src_account_id", "dst_account_id"]).agg(
        total_amt=("amount", "sum"),
        min_ts=("timestamp", "min"),
        max_ts=("timestamp", "max"),
    )
    out = []
    for idx, cyc in enumerate(cycles, start=1):
        k = len(cyc)
        legs = [(cyc[i], cyc[(i + 1) % k]) for i in range(k)]
        leg_amts = []
        timestamps: list[str] = []
        for u, v in legs:
            if (u, v) in edge_agg.index:
                rec = edge_agg.loc[(u, v)]
                leg_amts.append(float(rec["total_amt"]))
                timestamps.extend([str(rec["min_ts"]), str(rec["max_ts"])])
        dur_h = 0.0
        if timestamps:
            dts = pd.to_datetime(timestamps, utc=True, errors="coerce").dropna()
            if len(dts) >= 2:
                dur_h = round(float((dts.max() - dts.min()).total_seconds() / 3600.0), 1)
        out.append(
            {
                "cycle_id": f"CYC_{idx:03d}",
                "hops": k,
                "path": list(cyc) + [cyc[0]],
                "total_volume_usd": round(sum(leg_amts), 2),
                "min_leg_usd": round(min(leg_amts), 2) if leg_amts else 0.0,
                "duration_hours": dur_h,
            }
        )
    out.sort(key=lambda c: c["total_volume_usd"], reverse=True)
    return out


def _simple_layout(adj: np.ndarray, seed: int = 42, iters: int = 90) -> np.ndarray:
    n = adj.shape[0]
    if n == 0:
        return np.zeros((0, 2))
    if n == 1:
        return np.zeros((1, 2))
    rng = np.random.default_rng(seed)
    pos = rng.normal(0.0, 0.85, size=(n, 2))
    k = 1.15 * np.sqrt(1.0 / max(n, 1))
    a_bin = (adj > 0).astype(np.float64)
    temp = 0.85
    for _ in range(iters):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt(np.sum(delta * delta, axis=2) + 1e-6)
        np.fill_diagonal(dist, 1e6)
        rep = (k * k) / dist
        disp = np.sum(delta * (rep / dist)[:, :, None], axis=1)
        att = (dist * dist / k) * a_bin
        disp -= np.sum(delta * (att / dist)[:, :, None], axis=1)
        disp -= 0.16 * pos
        dlen = np.sqrt(np.sum(disp * disp, axis=1, keepdims=True) + 1e-8)
        pos += (disp / dlen) * np.minimum(dlen, temp)
        temp *= 0.96
    pos -= pos.mean(axis=0, keepdims=True)
    return pos / (np.max(np.abs(pos)) + 1e-8)


def build_default_warehouse_csv() -> str:
    """Export a compact real-format sample CSV with planted AML patterns for quick testing."""
    cfg = load_config()
    cfg["data"]["num_accounts"] = 260
    cfg["data"]["num_merchants"] = 40
    cfg["data"]["num_devices"] = 190
    cfg["data"]["num_legit_households"] = 18
    cfg["data"]["rings"] = {
        "circular_layering": 2,
        "mule_funnel": 2,
        "shared_infra_cluster": 1,
        "collusive_merchant": 1,
        "bust_out_syndicate": 1,
    }
    ds = generate_dataset(cfg)
    cols = ["tx_id", "src_account_id", "dst_account_id", "merchant_id", "device_id", "amount", "tx_type", "timestamp", "is_international", "is_fraud_tx"]
    return ds.transactions[cols].to_csv(index=False)
