"""FastAPI REST service exposing FraudGraph AI alerts, rings, SQL typologies, and dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

from fraudgraph.config import load_config, resolve_repo_path
from fraudgraph.database import connect, parse_named_queries

app = FastAPI(
    title="FraudGraph AI API",
    version="1.0.0",
    description="Coordinated financial fraud detection service backed by SQLite, Graph Analytics, and GraphSAGE GNN.",
)


def _paths() -> dict[str, Path]:
    cfg = load_config()
    return {
        "db": resolve_repo_path(cfg["data"]["db_path"]),
        "reports": resolve_repo_path(cfg["outputs"]["reports_dir"]),
        "reporting_threshold": float(cfg["data"]["reporting_threshold"]),
        "struct_low": float(cfg["data"]["structuring_low"]),
        "struct_high": float(cfg["data"]["structuring_high"]),
        "sim_days": int(cfg["data"]["simulation_days"]),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    p = _paths()
    return {"status": "ok", "database_ready": p["db"].exists(), "reports_ready": (p["reports"] / "metrics.json").exists()}


@app.get("/api/v1/summary")
def get_summary() -> dict[str, Any]:
    p = _paths()
    metrics_file = p["reports"] / "metrics.json"
    if not metrics_file.exists():
        raise HTTPException(status_code=404, detail="Pipeline outputs not found. Run `python -m fraudgraph run` first.")
    return json.loads(metrics_file.read_text(encoding="utf-8"))


@app.get("/api/v1/alerts")
def get_alerts(
    tier: str | None = Query(default=None, description="Filter by CRITICAL, HIGH, MEDIUM, or LOW"),
    ring_id: str | None = Query(default=None, description="Filter by detected_ring_id"),
    limit: int = Query(default=50, ge=1, le=500),
) -> list[dict[str, Any]]:
    p = _paths()
    if not p["db"].exists():
        raise HTTPException(status_code=404, detail="Database not initialized.")
    conn = connect(p["db"])
    try:
        clauses = []
        params: list[Any] = []
        if tier:
            clauses.append("risk_tier = ?")
            params.append(tier.upper())
        if ring_id:
            clauses.append("detected_ring_id = ?")
            params.append(ring_id)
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
        raise HTTPException(status_code=404, detail="SAR packets not found. Run `python -m fraudgraph run` first.")
    return json.loads(sar_file.read_text(encoding="utf-8"))


@app.get("/api/v1/accounts/{account_id}")
def get_account_detail(account_id: str) -> dict[str, Any]:
    p = _paths()
    if not p["db"].exists():
        raise HTTPException(status_code=404, detail="Database not initialized.")
    conn = connect(p["db"])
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


@app.get("/api/v1/typologies/{name}")
def get_typology_query(name: str, limit: int = Query(default=25, ge=1, le=200)) -> dict[str, Any]:
    p = _paths()
    if not p["db"].exists():
        raise HTTPException(status_code=404, detail="Database not initialized.")
    queries = parse_named_queries()
    if name not in queries:
        raise HTTPException(status_code=404, detail=f"Unknown typology query '{name}'. Available: {list(queries.keys())}")
    conn = connect(p["db"])
    try:
        params = {
            "max_day": p["sim_days"],
            "cutoff_ts": "2099-01-01T00:00:00Z",
            "reporting_threshold": p["reporting_threshold"],
            "struct_low": p["struct_low"],
            "struct_high": p["struct_high"],
        }
        rows = conn.execute(queries[name], params).fetchmany(limit)
        return {"typology": name, "count": len(rows), "rows": [dict(r) for r in rows]}
    finally:
        conn.close()


@app.get("/dashboard", response_class=HTMLResponse)
def get_dashboard() -> FileResponse:
    p = _paths()
    dash_path = p["reports"] / "dashboard.html"
    if not dash_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard not generated yet.")
    return FileResponse(dash_path, media_type="text/html")
