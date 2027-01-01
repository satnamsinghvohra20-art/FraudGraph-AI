"""Real-data full-stack FraudGraph AI v3.0 web console generator.

Builds a responsive dark-mode Investigator Console wired to the LIVE Python FastAPI backend:
  - Upload & Analyze ANY real transaction CSV (PaySim, bank wires, UPI/P2P, card logs)
  - Live Network Graph Explorer with pan/zoom, search, ring isolation & analyst triage notes
  - Live Risk Scorer calling POST /api/v1/score on the Python server
  - Live Read-Only SQLite SQL Console calling POST /api/v1/sql & GET /api/v1/schema
  - Model Benchmarks, 95% Bootstrap CIs, Ablation Study & SAR Case Queue (CSV/JSON export)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudgraph.graph_engine import FinancialGraph
from fraudgraph.visualize import TYPOLOGY_COLORS, _spring_layout


def generate_web_console(
    graph: FinancialGraph,
    accounts_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    detected_rings: list[dict[str, Any]],
    metrics_payload: dict[str, Any],
    model_curves: dict[str, dict[str, list[float]]],
    sql_workbench: list[dict[str, Any]],
    output_html: Path,
    site_dir: Path | None = None,
    figures_dir: Path | None = None,
    seed: int = 42,
) -> None:
    """Emit the real full-stack FraudGraph AI v3.0 web console."""
    rng = np.random.default_rng(seed)
    alert_map = alerts_df.set_index("account_id").to_dict(orient="index")
    risk_vec = alerts_df.set_index("account_id")["risk_score"].reindex(graph.account_ids).fillna(0.0).to_numpy()

    flagged_or_fraud = np.where((risk_vec >= 42.0) | (accounts_df["ground_truth_fraud"].to_numpy() == 1))[0]
    others = np.setdiff1d(np.arange(len(graph.account_ids)), flagged_or_fraud)
    ctx = rng.choice(others, size=min(85, len(others)), replace=False) if len(others) > 0 else np.array([], dtype=int)
    selected = np.unique(np.concatenate([flagged_or_fraud, ctx]))

    sub_adj = graph.adj_undir_combined[selected][:, selected].toarray()
    pos = _spring_layout(sub_adj, seed=seed, iterations=130, k_scale=1.18)

    nodes_payload = []
    for i, g_idx in enumerate(selected):
        aid = graph.account_ids[int(g_idx)]
        a_row = alert_map.get(aid, {})
        acc_row = accounts_df.iloc[int(g_idx)]
        reasons = json.loads(a_row.get("reason_codes_json", "[]")) if a_row else []
        nodes_payload.append(
            {
                "id": aid,
                "x": round(float(pos[i, 0]), 4),
                "y": round(float(pos[i, 1]), 4),
                "risk": round(float(a_row.get("risk_score", 0.0)), 1),
                "tier": str(a_row.get("risk_tier", "LOW")),
                "ring": a_row.get("detected_ring_id") or "",
                "typology": str(acc_row["ground_truth_typology"]),
                "account_type": str(acc_row["account_type"]),
                "gnn": round(float(a_row.get("graphsage_prob", 0.0)) * 100.0, 1),
                "gbdt": round(float(a_row.get("gbdt_prob", 0.0)) * 100.0, 1),
                "unsup": round(float(a_row.get("unsupervised_score", 0.0)) * 100.0, 1),
                "sql": round(float(a_row.get("sql_typology_score", 0.0)) * 100.0, 1),
                "vol": round(float(a_row.get("total_volume_usd", 0.0)), 2),
                "reasons": reasons,
            }
        )

    edges_payload = []
    tx_coo = graph.adj_dir_weight[selected][:, selected].tocoo()
    for r, c, v in zip(tx_coo.row, tx_coo.col, tx_coo.data):
        if r != c:
            edges_payload.append({"s": int(r), "t": int(c), "k": "tx", "w": round(float(v), 0)})
    inf_coo = graph.adj_infra[selected][:, selected].tocoo()
    for r, c, v in zip(inf_coo.row, inf_coo.col, inf_coo.data):
        if r < c:
            edges_payload.append({"s": int(r), "t": int(c), "k": "infra", "w": round(float(v), 2)})

    slim_curves: dict[str, dict[str, list[float]]] = {}
    for m_name, cdict in model_curves.items():
        def _thin(arr: list[float], max_pts: int = 80) -> list[float]:
            if len(arr) <= max_pts:
                return [round(float(v), 4) for v in arr]
            idxs = np.linspace(0, len(arr) - 1, max_pts, dtype=int)
            return [round(float(arr[i]), 4) for i in idxs]
        slim_curves[m_name] = {
            "fpr": _thin(cdict["fpr"]),
            "tpr": _thin(cdict["tpr"]),
            "recall": _thin(cdict["recall"]),
            "precision": _thin(cdict["precision"]),
        }

    alerts_table = []
    for _, row in alerts_df.head(250).iterrows():
        alerts_table.append(
            {
                "account_id": str(row["account_id"]),
                "ring": str(row["detected_ring_id"] or ""),
                "risk": round(float(row["risk_score"]), 2),
                "tier": str(row["risk_tier"]),
                "gnn": round(float(row["graphsage_prob"]) * 100.0, 1),
                "gbdt": round(float(row["gbdt_prob"]) * 100.0, 1),
                "unsup": round(float(row["unsupervised_score"]) * 100.0, 1),
                "sql": round(float(row["sql_typology_score"]) * 100.0, 1),
                "vol": round(float(row["total_volume_usd"]), 2),
                "reasons": json.loads(row["reason_codes_json"]),
            }
        )

    embedded = {
        "dataset_id": None,
        "dataset_label": "Baseline Warehouse (1,600 accounts / 17,379 tx)",
        "nodes": nodes_payload,
        "edges": edges_payload,
        "rings": detected_rings[:25],
        "alerts": alerts_table,
        "models": metrics_payload["models"],
        "curves": slim_curves,
        "features": metrics_payload["top_features"],
        "ablation": metrics_payload.get("ablation_study", []),
        "typology_breakdown": metrics_payload["typology_breakdown"],
        "sql_workbench": sql_workbench,
        "colors": TYPOLOGY_COLORS,
        "summary": metrics_payload["dataset_summary"],
        "ring_detection": metrics_payload["ring_detection"],
    }
    data_json = json.dumps(embedded, separators=(",", ":")).replace("</script>", "<\\/script>")

    summary = metrics_payload["dataset_summary"]
    hybrid_m = metrics_payload["models"].get("FraudGraph Hybrid Ensemble", {})
    ring_m = metrics_payload["ring_detection"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>FraudGraph AI — Real-Time Coordinated Fraud Detection Platform</title>
<style>
  :root {{
    --bg: #080f1d; --panel: #0f172a; --panel-2: #162036; --border: #263449;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #f43f5e; --green: #22c55e;
    --amber: #f59e0b; --cyan: #38bdf8; --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}
  header {{ padding: 13px 22px; border-bottom: 1px solid var(--border); background: #0a1222; display: flex; flex-wrap: wrap; gap: 10px; justify-content: space-between; align-items: center; }}
  .brand {{ display: flex; align-items: center; gap: 10px; }}
  .brand-mark {{ width: 32px; height: 32px; border-radius: 9px; background: linear-gradient(135deg, #f43f5e, #a855f7); display: grid; place-items: center; font-weight: 800; font-size: 14px; }}
  .brand h1 {{ margin: 0; font-size: 17px; }}
  .brand small {{ color: var(--muted); font-size: 11px; display: block; }}
  .header-links {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
  .badge {{ font-size: 11px; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: var(--panel-2); color: #cbd5e1; text-decoration: none; }}
  .badge.live {{ border-color: rgba(34,197,94,.5); color: #86efac; }}
  .badge.warn {{ border-color: rgba(245,158,11,.5); color: #fcd34d; }}
  nav.tabs {{ display: flex; gap: 5px; padding: 10px 22px 0; border-bottom: 1px solid var(--border); background: #0a1222; overflow-x: auto; }}
  .tab {{ padding: 9px 14px; font-size: 13px; color: var(--muted); cursor: pointer; border: 1px solid transparent; border-bottom: none; border-radius: 9px 9px 0 0; background: transparent; white-space: nowrap; }}
  .tab:hover {{ color: var(--text); background: rgba(30,41,59,.45); }}
  .tab.active {{ color: var(--text); background: var(--bg); border-color: var(--border); font-weight: 600; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; padding: 14px 22px 6px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 13px; }}
  .kpi .lbl {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.45px; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 2px; }}
  .kpi .sub {{ font-size: 10.5px; color: var(--muted); margin-top: 1px; }}
  main {{ padding: 12px 22px 28px; }}
  .view {{ display: none; }}
  .view.active {{ display: block; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }}
  .grid-graph {{ display: grid; grid-template-columns: 1fr 380px; gap: 12px; min-height: 590px; }}
  .canvas-wrap {{ position: relative; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; min-height: 590px; }}
  canvas#net {{ width: 100%; height: 100%; min-height: 590px; display: block; cursor: grab; }}
  .toolbar {{ position: absolute; top: 10px; left: 10px; right: 10px; display: flex; justify-content: space-between; gap: 6px; flex-wrap: wrap; pointer-events: none; }}
  .toolbar > * {{ pointer-events: auto; }}
  .btn {{ background: rgba(15,23,42,.92); color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 6px 10px; font-size: 11.5px; cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; gap: 5px; }}
  .btn:hover {{ border-color: #64748b; }}
  .btn.active {{ border-color: var(--accent); background: rgba(244,63,94,.22); }}
  .btn.primary {{ background: #e11d48; border-color: #f43f5e; font-weight: 600; }}
  .btn.primary:hover {{ background: #f43f5e; }}
  .btn.green {{ background: rgba(34,197,94,.16); border-color: rgba(34,197,94,.5); color: #86efac; }}
  input, select, textarea {{ background: #0a1222; color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 6px 9px; font-size: 12px; font-family: inherit; }}
  textarea.sql-editor {{ width: 100%; min-height: 185px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; line-height: 1.5; resize: vertical; }}
  .legend {{ position: absolute; bottom: 10px; left: 10px; background: rgba(8,15,29,.88); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 11px; display: flex; gap: 10px; flex-wrap: wrap; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
  .tooltip {{ position: absolute; pointer-events: none; display: none; background: rgba(8,15,29,.95); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 11px; z-index: 10; max-width: 240px; }}
  h2 {{ font-size: 14px; margin: 0 0 10px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  h3 {{ font-size: 13px; margin: 12px 0 6px; }}
  .bar-row {{ margin: 7px 0; font-size: 12px; }}
  .bar-bg {{ height: 8px; background: #1e293b; border-radius: 4px; overflow: hidden; margin-top: 3px; }}
  .bar-fill {{ height: 100%; border-radius: 4px; transition: width .2s ease; }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; margin: 2px 3px 2px 0; background: #1e293b; border: 1px solid #334155; }}
  .tier-CRITICAL {{ color: #fda4af; border-color: rgba(244,63,94,.55); background: rgba(244,63,94,.16); }}
  .tier-HIGH {{ color: #fcd34d; border-color: rgba(245,158,11,.55); background: rgba(245,158,11,.15); }}
  .tier-MEDIUM {{ color: #7dd3fc; border-color: rgba(56,189,248,.45); background: rgba(56,189,248,.12); }}
  .tier-LOW {{ color: #94a3b8; }}
  .status-CONFIRMED_FRAUD {{ color: #fda4af; border-color: #f43f5e; background: rgba(244,63,94,.2); }}
  .status-ESCALATED_SAR {{ color: #fcd34d; border-color: #f59e0b; background: rgba(245,158,11,.2); }}
  .status-FALSE_POSITIVE {{ color: #86efac; border-color: #22c55e; background: rgba(34,197,94,.16); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 7px 6px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
  tr:hover td {{ background: rgba(30,41,59,.45); }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .scorer-grid {{ display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 14px; }}
  .sql-grid {{ display: grid; grid-template-columns: 270px 1fr; gap: 14px; }}
  .dropzone {{ border: 2px dashed #334155; border-radius: 12px; padding: 26px; text-align: center; background: #0a1222; cursor: pointer; transition: border-color .15s; }}
  .dropzone.drag {{ border-color: var(--accent); background: rgba(244,63,94,.08); }}
  .field {{ margin-bottom: 10px; }}
  .field label {{ display: flex; justify-content: space-between; font-size: 12px; color: #cbd5e1; margin-bottom: 4px; }}
  .field input[type=range] {{ width: 100%; accent-color: #f43f5e; }}
  .gauge {{ font-size: 46px; font-weight: 800; letter-spacing: -1px; margin: 4px 0; }}
  pre.sql-box {{ background: #070d19; border: 1px solid var(--border); border-radius: 9px; padding: 11px; overflow-x: auto; font-size: 11.5px; color: #cbd5e1; max-height: 220px; }}
  .curve-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 14px; }}
  canvas.chart {{ width: 100%; height: 270px; background: #0a1222; border: 1px solid var(--border); border-radius: 9px; display: block; }}
  .alert-box {{ padding: 9px 12px; border-radius: 8px; font-size: 12px; margin-top: 10px; }}
  .alert-err {{ background: rgba(244,63,94,.14); border: 1px solid rgba(244,63,94,.5); color: #fecdd3; }}
  .alert-ok {{ background: rgba(34,197,94,.14); border: 1px solid rgba(34,197,94,.5); color: #bbf7d0; }}
  @media (max-width: 980px) {{
    .grid-graph, .two-col, .scorer-grid, .curve-grid, .sql-grid {{ grid-template-columns: 1fr; }}
  }}

  :root{{--bg:#0a111c;--panel:#111e2d;--panel-2:#17283a;--muted:#a3b4c9;--border:#27394b;--mint:#5ce1c0;--accent:#ff8491;color-scheme:dark}}
  body{{padding-left:234px;font-size:14px}}
  button,input,select,summary{{font:inherit}}
  button,summary{{cursor:pointer}}
  :focus-visible{{outline:3px solid #75c6ff;outline-offset:3px}}
  .rail{{position:fixed;inset:0 auto 0 0;width:234px;padding:24px 15px;display:flex;flex-direction:column;overflow:auto;background:#0d1826;border-right:1px solid var(--border);z-index:5}}
  .brand{{padding:0 7px 10px}}
  .brand-mark{{background:var(--mint);color:#102637}}
  .brand h1{{font-size:18px;letter-spacing:-.55px}}
  .brand span,.link{{color:var(--mint)}}
  nav.tabs{{flex-direction:column;padding:0;overflow:visible;border:0;background:none}}
  .group{{font-size:10px;letter-spacing:1.6px;text-transform:uppercase;color:#889bb4;font-weight:650;margin:26px 12px 7px}}
  .tab,.tab.active{{border:0;display:flex;align-items:center;gap:12px;border-radius:9px;padding:12px;font-size:14px}}
  .tab.active,.tab:hover,.btn.active{{color:var(--mint);background:#153439}}
  .resources{{margin-top:auto;padding:34px 10px 0;display:flex;gap:20px}}
  .resources a{{color:var(--muted);font-size:12px;text-decoration:none}}
  header{{padding:16px 3.5%;background:transparent;flex-wrap:nowrap}}
  .source,.row-head,.page-intro,.lbl,.risk-line{{display:flex;align-items:center;gap:12px}}
  .source{{flex-wrap:wrap;gap:8px 14px;min-width:0;color:var(--muted);font-size:13px}}
  #ds-badge{{overflow-wrap:anywhere}}
  .row-head,.page-intro{{justify-content:space-between;flex-wrap:wrap}}
  .exports{{position:relative}}
  summary.btn{{list-style:none}}
  .exports>div{{position:absolute;right:0;top:calc(100% + 6px);width:185px;z-index:10;padding:7px;background:var(--panel-2);border:1px solid var(--border);border-radius:12px;box-shadow:0 18px 40px #0007}}
  .exports button,.link,.risk-line,.account{{background:none;border:0;color:inherit;text-align:left}}
  .exports button{{width:100%;padding:10px}}
  .exports button:hover,.risk-line:hover,.account:hover{{background:#1a3042}}
  main{{max-width:1480px;margin:auto;padding:30px 3.5% 60px}}
  .page-intro{{margin-bottom:24px}}
  #view-title{{font-size:clamp(26px,3vw,34px);line-height:1.2;letter-spacing:-1px;margin:0;outline:none;border:0;padding:0}}
  .page-intro p,.home-grid p,.note,.guide{{color:var(--muted);line-height:1.65;margin:6px 0 0}}
  .btn{{font-size:13px;padding:9px 13px;border-radius:8px;justify-content:center;gap:8px}}
  .btn.primary{{background:var(--mint);color:#082225;border:0;font-weight:700;padding:12px 17px}}
  .btn.primary:hover{{background:#92f5d9}}
  .btn:disabled{{opacity:.45;cursor:not-allowed}}
  .btn[hidden]{{display:none}}
  .kpis{{grid-template-columns:repeat(3,minmax(0,1fr));padding:0;gap:16px;margin-bottom:18px}}
  .kpi,.card{{padding:22px;border-radius:15px;min-width:0}}
  .card{{overflow:auto}}
  .kpi .lbl{{font-size:14px;text-transform:none;letter-spacing:0;gap:8px}}
  .kpi svg{{color:var(--mint)}}
  .kpi .val{{font-size:32px;letter-spacing:-1px;margin:7px 0 0}}
  .kpi .sub{{font-size:13px}}
  #kpi-crit,.kpi:nth-child(2) svg{{color:var(--accent)}}
  .kpi:nth-child(3) svg{{color:#9cbfff}}
  .home-grid{{display:grid;grid-template-columns:minmax(0,1.75fr) minmax(275px,1fr);gap:18px}}
  .card h2{{font-size:17px;letter-spacing:-.3px}}
  .home-grid h2{{margin:0;padding:0;border:0}}
  .home-grid p,.link,.note{{font-size:13px}}
  .link{{padding:5px 0;color:var(--mint);font-weight:600}}
  #priority{{margin-top:16px}}
  .account{{width:100%;padding:14px 3px;display:grid;grid-template-columns:1fr auto 48px 12px;gap:12px;align-items:center;border-top:1px solid var(--border)}}
  .account span{{min-width:0;overflow-wrap:anywhere}}
  .account small{{display:block;color:var(--muted);font-size:12px;margin-top:3px}}
  .account strong{{font-variant-numeric:tabular-nums;text-align:right;font-size:16px}}
  .account em{{font-size:21px;color:var(--muted);font-style:normal}}
  .wheel{{width:156px;height:156px;border-radius:100%;margin:22px auto;display:grid;place-items:center;transform:rotate(0)}}
  .wheel>div{{width:124px;height:124px;border-radius:100%;background:var(--panel);display:grid;place-content:center;text-align:center;color:var(--muted);font-size:13px}}
  .wheel strong{{font-size:28px;color:var(--text)}}
  .risk-line{{width:100%;padding:9px 4px;border-radius:7px}}
  .risk-line i{{width:10px;height:10px;border-radius:50%}}
  .risk-line b{{margin-left:auto}}
  .note{{margin-top:20px;border-left:3px solid var(--mint);padding:4px 14px}}
  .note b{{color:var(--text);margin-right:8px}}
  .dropzone{{padding:36px 16px;margin-top:16px;border-color:#427a79;background:#102b32}}
  .dropzone:hover{{border-color:var(--mint)}}
  .field label,th,td{{font-size:13px}}
  #run-analyze-btn{{width:100%}}
  .view :is(.two-col,.grid-graph,.scorer-grid,.curve-grid,.sql-grid)>*{{min-width:0}}
  .toolbar>div{{max-width:100%;flex-wrap:wrap}}
  #view-sar input,#view-sar select{{max-width:100%}}
  @media(max-width:1140px){{
    body{{padding:0}}
    .rail{{position:static;width:auto;padding:16px 3.5% 10px;border-bottom:1px solid var(--border)}}
    .brand{{padding-left:0}}
    nav.tabs{{flex-direction:row;overflow-x:auto;padding:4px}}
    .group{{display:none}}
    .tab,.tab.active{{padding:10px;font-size:13px}}
    .resources{{position:absolute;right:4%;top:23px;padding:0}}
  }}
  @media(max-width:800px){{
    .home-grid,.kpis{{grid-template-columns:1fr;gap:12px}}
    .kpis{{gap:0;border:1px solid var(--border);border-radius:12px;overflow:hidden}}
    .kpi{{display:grid;grid-template-columns:1fr auto;align-items:center;border:0;border-radius:0;padding:12px 16px}}
    .kpi+.kpi{{border-top:1px solid var(--border)}}
    .kpi .val{{grid-area:1/2/3/3;font-size:24px;margin:0}}
    .kpi .sub{{padding-left:27px;font-size:12px}}
    .card{{padding:16px}}
    .account{{gap:6px;grid-template-columns:1fr auto 38px 9px}}
    main{{padding-top:20px}}
    .page-intro{{margin-bottom:16px}}
    .page-intro .btn{{width:100%}}
    .source{{display:grid}}
    .resources a{{font-size:11px}}
    .resources{{gap:10px}}
  }}
</style>
</head>
<body>
<aside class="rail">
<div class="brand"><div class="brand-mark"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12 8a3 3 0 1 0 0-6 3 3 0 1 0 0 6M5 21a3 3 0 1 0 0-6 3 3 0 1 0 0 6M19 21a3 3 0 1 0 0-6 3 3 0 1 0 0 6M10 8l-4 7m8-7 4 7M8 18h8"/></svg></div><h1>FraudGraph <span>AI</span></h1></div>
<nav class="tabs" aria-label="Workspace">
<div class="group">Workspace</div>
<button class="tab active" data-tab="overview" aria-current="true"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"/></svg>Overview</button>

<button class="tab" data-tab="upload" aria-current="false"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V3m-6 6 6-6 6 6M3 15v5h18v-5"/></svg>Import transactions</button>
<div class="group">Investigate</div>
<button class="tab" data-tab="sar" aria-current="false"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M5 3h14v18H5zM9 8h6m-6 4h6m-6 4h3"/></svg>Review alerts</button>

<button class="tab" data-tab="graph" aria-current="false"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12 8a3 3 0 1 0 0-6 3 3 0 1 0 0 6M5 21a3 3 0 1 0 0-6 3 3 0 1 0 0 6M19 21a3 3 0 1 0 0-6 3 3 0 1 0 0 6M10 8l-4 7m8-7 4 7M8 18h8"/></svg>Account network</button>

<button class="tab" data-tab="forensics" aria-current="false"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7h17l-4-4m5 14H4l4 4"/></svg>Money flows</button>

<button class="tab" data-tab="scorer" aria-current="false"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 18a10 10 0 1 1 18 0M12 14l5-6M5 18h14"/></svg>Check a transaction</button>
<div class="group">Advanced</div>
<button class="tab" data-tab="sql" aria-current="false"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M8 6l-6 6 6 6m8-12 6 6-6 6M14 3l-4 18"/></svg>SQL explorer</button>

<button class="tab" data-tab="benchmarks" aria-current="false"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20V10m8 10V4m8 16v-7"/></svg>Model results</button>
</nav>
<div class="resources"><a href="/docs" target="_blank" rel="noopener">API docs ↗</a><a href="https://github.com/satnamsinghvohra20-art/FraudGraph-AI" target="_blank" rel="noopener">GitHub ↗</a></div>
</aside>
<header>
<div class="source"><span class="badge warn" id="mode-badge" role="status">Connecting…</span><span id="ds-badge">Demo data</span></div>
<details class="exports"><summary class="btn">Export <svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg></summary><div>
<button onclick="exportAlertsCSV()">Alerts (.csv)</button>
<button onclick="exportSARJSON()">Case data (.json)</button>
<button onclick="printSARReport()">Print report</button></div></details>
</header>
<main>
<div class="page-intro"><div><h2 id="view-title" tabindex="-1">Overview</h2><p id="view-help">See which accounts to review first.</p></div>
<button id="import-action" class="btn primary" onclick="goToView('upload')"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V3m-6 6 6-6 6 6M3 15v5h18v-5"/></svg> Import CSV</button></div>
<section id="view-overview" class="view active">
<div class="kpis" id="kpi-strip">
<div class="kpi"><div class="lbl"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12 8a3 3 0 1 0 0-6 3 3 0 1 0 0 6M5 21a3 3 0 1 0 0-6 3 3 0 1 0 0 6M19 21a3 3 0 1 0 0-6 3 3 0 1 0 0 6M10 8l-4 7m8-7 4 7M8 18h8"/></svg>Accounts</div><div class="val" id="kpi-acc">–</div><div class="sub" id="kpi-tx"></div></div>
<div class="kpi"><div class="lbl"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M5 3h14v18H5zM9 8h6m-6 4h6m-6 4h3"/></svg>High or critical alerts</div><div class="val" id="kpi-crit">–</div><div class="sub" id="kpi-cycles">In the alert queue</div></div>
<div class="kpi"><div class="lbl"><svg viewBox="0 0 24 24" aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7h17l-4-4m5 14H4l4 4"/></svg>Possible rings</div><div class="val" id="kpi-rings">–</div><div class="sub" id="kpi-ring-sub">Groups of connected accounts</div></div>
</div>
<div class="home-grid">
<div class="card"><div class="row-head"><h2>Priority accounts</h2><button class="link" onclick="openQueue()">View all alerts →</button></div>
<p>Highest risk scores first, out of 100. Select an account to review the alert.</p>
<div id="priority"></div></div>
<div class="card breakdown"><h2>Alerts by risk level</h2><div class="wheel" aria-hidden="true"><div><strong id="total"></strong>Alerts</div></div><div id="distribution"></div></div>
</div>
<div class="note"><b>How to read these results</b> A higher score means more warning signs. Check the transactions and connections before drawing conclusions. A flag alone does not prove fraud.</div>
</section>

  <!-- TAB 1: UPLOAD & ANALYZE REAL DATA -->
  <section id="view-upload" class="view">
    <div class="two-col">
      <div class="card">
        <h2>1. Choose a file</h2>
        <p class="guide">Use a CSV with sender, recipient and amount columns. PaySim files work too. Use anonymized data only. Your file is sent to the server when you run the analysis.</p>
        <div class="dropzone" id="dropzone" role="button" tabindex="0" onclick="document.getElementById('csv-file').click()">
          <input type="file" id="csv-file" accept=".csv,text/csv" style="display:none" />
          <div style="font-size:14px;font-weight:600;margin-bottom:4px">Drop a transaction CSV here or click to browse</div>
          <div style="font-size:11.5px;color:var(--muted)">Up to 4.2 MB and 15,000 rows</div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;">
          <a class="btn" href="/api/v1/sample-csv" download="fraudgraph_sample_transactions.csv">Download example</a>
          <button class="btn" onclick="loadSampleIntoUploader()">Try sample data</button>
          <button class="btn" onclick="resetBaseline()">Restore demo</button>
        </div>
        <div id="upload-status"></div>
      </div>

      <div class="card">
        <h2>2. Check your columns</h2>
        <div class="field">
          <label>Flag amounts near (USD) <b id="lbl-thr">$10,000</b></label>
          <input type="range" id="ana-threshold" min="1000" max="50000" step="500" value="10000" oninput="document.getElementById('lbl-thr').textContent='$'+Number(this.value).toLocaleString()" />
        </div>
        <div id="mapper-box" style="font-size:12px;color:var(--muted);">
          Select a CSV file to preview headers and confirm column mapping.
        </div>
        <div style="margin-top:14px;">
          <button class="btn primary" id="run-analyze-btn" onclick="runRealAnalysis()" disabled>3. Analyze transactions</button>
        </div>
        <div id="analyze-summary" role="status" style="margin-top:12px;"></div>
      </div>
    </div>
  </section>

  <!-- TAB 2: NETWORK GRAPH EXPLORER -->
  <section id="view-graph" class="view">
    <div class="grid-graph">
      <div class="canvas-wrap">
        <div class="toolbar">
          <div style="display:flex;gap:5px;flex-wrap:wrap;" id="filters"></div>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            <input id="node-search" placeholder="Search account..." style="width:140px;" />
            <button class="btn" id="toggle-infra" onclick="toggleInfra()">Infra: ON</button>
            <button class="btn" onclick="resetView()">Reset Zoom</button>
          </div>
        </div>
        <canvas id="net"></canvas>
        <div class="tooltip" id="tip"></div>
        <div class="legend" id="legend"></div>
      </div>
      <div class="card" style="max-height:620px;overflow-y:auto;">
        <h2 id="panel-title">Account Inspector</h2>
        <div id="node-detail" style="font-size:12px;color:var(--muted);">Click any node to inspect SQL + Graph + GNN signals, reason codes, and record an investigator triage decision.</div>
        <h2 style="margin-top:16px;">Possible rings</h2>
        <div style="max-height:230px;overflow-y:auto;">
          <table id="ring-table"><thead><tr><th>Ring</th><th>Size</th><th>Avg</th><th>Volume</th></tr></thead><tbody></tbody></table>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2.5: FORENSICS & CYCLES -->
  <section id="view-forensics" class="view">
    <div class="curve-grid">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <h2 style="margin:0;border:none;padding:0;">Benford's Law First-Digit Test</h2>
          <span class="pill" id="benford-badge">Loading...</span>
        </div>
        <canvas id="benford-canvas" class="chart"></canvas>
        <div style="font-size:11px;color:var(--muted);margin-top:6px;" id="benford-meta">Compares observed leading-digit frequencies (1–9) against theoretical Benford expectation log₁₀(1 + 1/d). Fabricated/round amounts elevate MAD above 0.015.</div>
      </div>
      <div class="card">
        <h2>Payments near the reporting limit</h2>
        <canvas id="hist-canvas" class="chart"></canvas>
        <div style="font-size:11px;color:var(--muted);margin-top:6px;">Amber/crimson bars highlight the 75%–100% structuring band right below the reporting threshold.</div>
      </div>
    </div>
    <div class="card" style="margin-bottom:14px;">
      <h2>Daily Transaction Volume &amp; High-Risk Activity Timeline</h2>
      <canvas id="timeline-canvas" class="chart"></canvas>
    </div>
    <div class="card">
      <h2>Transfers that return to the starting account</h2>
      <div style="max-height:290px;overflow-y:auto;">
        <table id="cycles-table"><thead><tr><th>Cycle ID</th><th>Hops</th><th>Directed Flow Path</th><th>Total Volume</th><th>Duration (h)</th></tr></thead><tbody></tbody></table>
      </div>
    </div>
  </section>

  <!-- TAB 3: LIVE SQL CONSOLE -->
  <section id="view-sql" class="view">
    <div class="sql-grid">
      <div class="card" style="max-height:620px;overflow-y:auto;">
        <h2>SQLite Schema</h2>
        <div id="schema-list" style="font-size:11.5px;color:var(--muted);">Loading live schema...</div>
        <h2 style="margin-top:14px;">Saved queries</h2>
        <div id="sql-templates" style="display:flex;flex-direction:column;gap:5px;"></div>
      </div>
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
          <h2 style="margin:0;border:none;padding:0;">Live Read-Only SQL Console (SQLite)</h2>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <span style="font-size:11px;color:var(--muted)" id="sql-db-lbl">DB: default</span>
            <button class="btn" onclick="explainLiveSQL()">Explain Plan</button>
            <button class="btn primary" onclick="executeLiveSQL()">Run Query (Ctrl+Enter)</button>
          </div>
        </div>
        <textarea class="sql-editor" id="sql-editor">SELECT account_id, risk_score, risk_tier, detected_ring_id, total_volume_usd
FROM v_alert_queue
ORDER BY risk_score DESC
LIMIT 20;</textarea>
        <div id="sql-status" style="font-size:11.5px;color:var(--muted);margin-top:6px;">Read-only enforcement via <code>PRAGMA query_only = ON</code> (SELECT / WITH CTEs only).</div>
        <div style="overflow-x:auto;max-height:330px;margin-top:10px;">
          <table id="sql-results"><thead></thead><tbody></tbody></table>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 4: LIVE RISK SCORER -->
  <section id="view-scorer" class="view">
    <div class="scorer-grid">
      <div class="card">
        <h2>Transaction details</h2>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:14px;">
          <button class="btn" onclick="applyPreset('normal')">Normal Retail</button>
          <button class="btn" onclick="applyPreset('smurf')">Smurfing</button>
          <button class="btn" onclick="applyPreset('cycle')">Circular Layering</button>
          <button class="btn" onclick="applyPreset('mule')">Mule Hub</button>
          <button class="btn" onclick="applyPreset('bustout')">Bust-Out</button>
        </div>
        <div class="two-col">
          <div class="field"><label>Amount (USD) <b id="lbl-amt">$8,950</b></label><input type="range" id="sc-amount" min="10" max="20000" step="50" value="8950" oninput="scheduleScore()" /></div>
          <div class="field"><label>Rail / Type</label><select id="sc-type" style="width:100%" onchange="scheduleScore()"><option value="p2p">P2P</option><option value="wire" selected>Wire</option><option value="ach">ACH</option><option value="card">Card</option><option value="refund">Refund</option><option value="cashout">Cash-Out</option></select></div>
          <div class="field"><label>Hour UTC <b id="lbl-hour">2</b></label><input type="range" id="sc-hour" min="0" max="23" value="2" oninput="scheduleScore()" /></div>
          <div class="field"><label>Structuring Count (24h) <b id="lbl-struct">2</b></label><input type="range" id="sc-struct" min="0" max="8" value="2" oninput="scheduleScore()" /></div>
          <div class="field"><label>Shared Accounts/Device <b id="lbl-shared">4</b></label><input type="range" id="sc-shared" min="1" max="10" value="4" oninput="scheduleScore()" /></div>
          <div class="field"><label>Pass-Through Ratio <b id="lbl-pt">0.95</b></label><input type="range" id="sc-pt" min="0" max="1.5" step="0.05" value="0.95" oninput="scheduleScore()" /></div>
          <div class="field"><label>Dormancy Gap (Days) <b id="lbl-dorm">1</b></label><input type="range" id="sc-dorm" min="0" max="30" value="1" oninput="scheduleScore()" /></div>
          <div class="field"><label>Credit Util (24h) <b id="lbl-util">0.25</b></label><input type="range" id="sc-util" min="0" max="1.5" step="0.05" value="0.25" oninput="scheduleScore()" /></div>
          <div class="field"><label>Neighbor Avg Risk <b id="lbl-nbr">0.55</b></label><input type="range" id="sc-nbr" min="0" max="1" step="0.05" value="0.55" oninput="scheduleScore()" /></div>
          <div class="field"><label>Unique In-Senders (24h) <b id="lbl-in">3</b></label><input type="range" id="sc-in" min="0" max="10" value="3" oninput="scheduleScore()" /></div>
        </div>
        <div style="display:flex;gap:14px;flex-wrap:wrap;margin-top:8px;font-size:12px;">
          <label><input type="checkbox" id="sc-intl" checked onchange="scheduleScore()" /> International</label>
          <label><input type="checkbox" id="sc-emu" checked onchange="scheduleScore()" /> Emulator Device</label>
          <label><input type="checkbox" id="sc-cyc" onchange="scheduleScore()" /> In Directed Cycle</label>
        </div>
      </div>

      <div class="card">
        <h2>Risk score</h2>
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <div><div class="gauge" id="sc-gauge">0.0</div><div style="font-size:12px;color:var(--muted);">Composite Score (0–100)</div></div>
          <div style="text-align:right;"><span class="pill" id="sc-tier" style="font-size:13px;padding:5px 12px;">LOW</span><div style="font-size:12px;margin-top:6px;">Action: <b id="sc-action">AUTO_APPROVE</b></div><div style="font-size:10.5px;color:var(--muted);margin-top:3px;" id="sc-source">Calling /api/v1/score...</div></div>
        </div>
        <div id="sc-bars" style="margin-top:14px;"></div>
        <h3>Why this score?</h3>
        <div id="sc-reasons"></div>
        <h3>cURL Command</h3>
        <pre class="sql-box" id="sc-curl" style="max-height:140px;"></pre>
      </div>
    </div>
  </section>

  <!-- TAB 5: SAR QUEUE & TRIAGE -->
  <section id="view-sar" class="view">
    <div class="card" style="margin-bottom:14px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <h2 style="margin:0;border:none;padding:0;">Account alerts</h2>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <input id="alert-search" aria-label="Find an alert" placeholder="Search account or reason..." oninput="renderAlerts()" />
          <select id="alert-tier" aria-label="Filter by risk level" onchange="renderAlerts()"><option value="">All risk levels</option><option value="CRITICAL">CRITICAL</option><option value="HIGH">HIGH</option><option value="MEDIUM">MEDIUM</option><option value="LOW">LOW</option></select>
        </div>
      </div>
      <div style="max-height:380px;overflow-y:auto;">
        <p class="guide" id="queue-count" role="status"></p><table id="alerts-table"><thead><tr><th>Account</th><th>Ring</th><th>Risk</th><th>Tier</th><th>Status</th><th>GNN</th><th>GBDT</th><th>Unsup</th><th>SQL</th><th>Volume</th><th>Reasons</th></tr></thead><tbody></tbody></table>
      </div>
    </div>
    <div class="card">
      <h2>Case summaries by ring</h2>
      <div id="sar-cards" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px;"></div>
    </div>
  </section>

  <!-- TAB 6: BENCHMARKS -->
  <section id="view-benchmarks" class="view">
    <p class="guide" style="margin:0 0 16px">Hybrid model PR-AUC <b id="kpi-pr"></b> · <span id="kpi-pr-sub"></span></p>
    <div class="curve-grid">
      <div class="card"><h2>ROC Curves</h2><canvas id="roc-canvas" class="chart"></canvas></div>
      <div class="card"><h2>Precision-Recall Curves</h2><canvas id="pr-canvas" class="chart"></canvas></div>
    </div>
    <div class="card" style="margin-bottom:14px;overflow-x:auto;">
      <h2>Model Benchmark (95% Bootstrap CIs)</h2>
      <table id="bench-table"><thead><tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>PR 95% CI</th><th>F1</th><th>Precision</th><th>Recall</th><th>P@50</th><th>R@50</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="two-col">
      <div class="card"><h2>Feature Ablation Study</h2><div id="ablation-bars"></div></div>
      <div class="card"><h2>Top Permutation Signals</h2><div id="feat-bars"></div></div>
    </div>
  </section>
</main>

<script>
const BASELINE = {data_json};
let STATE = JSON.parse(JSON.stringify(BASELINE));
let uploadedCsvText = '';
let uploadedFileName = '';
let usingSample = false;
let apiOnline = false;
let scoreTimer = null;

const CURVE_COLORS = {{
  'SQL Rules Only': '#94a3b8', 'Tabular LogReg (SQL)': '#64748b', 'Tabular GBDT (SQL)': '#38bdf8',
  'Unsupervised Graph Anomaly': '#a855f7', 'Graph GBDT (SQL+Graph)': '#f59e0b',
  'GraphSAGE-3x GNN (NumPy)': '#22c55e', 'GraphSAGE+Diff (NumPy)': '#10b981',
  'GraphSAGE-2x + Diffusion': '#22c55e', 'Hybrid Ensemble': '#f43f5e', 'FraudGraph Hybrid Ensemble': '#f43f5e'
}};

const MAP_FIELDS = ['src_account_id','dst_account_id','amount','timestamp','tx_type','device_id','merchant_id','is_fraud'];
const ALIASES = {{
  src_account_id: ['src_account_id','nameorig','sender','from_account','from','src','source','origin','sender_id','account_id','user_id','payer'],
  dst_account_id: ['dst_account_id','namedest','receiver','to_account','to','dst','dest','destination','target','receiver_id','payee','counterparty','recipient'],
  amount: ['amount','amt','value','tx_amount','transaction_amount','usd','total'],
  timestamp: ['timestamp','ts','datetime','date','time','created_at','tx_time','step'],
  tx_type: ['tx_type','type','channel','method','rail','payment_type','transaction_type'],
  device_id: ['device_id','device','ip','ip_address','terminal_id','fingerprint'],
  merchant_id: ['merchant_id','merchant','vendor','store_id'],
  is_fraud: ['is_fraud_tx','is_fraud','isfraud','fraud','label','class','target']
}};

function esc(v) {{
  return String(v === null || v === undefined ? '' : v)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}}
function triageKey() {{ return 'fg_triage_' + (STATE.dataset_id || 'baseline'); }}
function loadTriage() {{ try {{ return JSON.parse(localStorage.getItem(triageKey()) || '{{}}'); }} catch {{ return {{}}; }} }}
function setTriage(accId, status, note) {{
  const map = loadTriage();
  map[accId] = {{ status, note: note || (map[accId]?.note || ''), updated: new Date().toISOString() }};
  localStorage.setItem(triageKey(), JSON.stringify(map));
  if (apiOnline) {{
    fetch('/api/v1/triage', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify({{ account_id: accId, status, note: map[accId].note, dataset_id: STATE.dataset_id || null }}) }}).catch(() => {{}});
  }}
  renderAlerts();
  if (selectedIdx !== null && STATE.nodes[selectedIdx]?.id === accId) inspectNode(selectedIdx);
}}
async function syncServerTriage() {{
  const requestedDataset = STATE;
  try {{
    const url = '/api/v1/triage' + (STATE.dataset_id ? '?dataset_id=' + encodeURIComponent(STATE.dataset_id) : '');
    const r = await fetch(url);
    if (!r.ok) return;
    const d = await r.json();
    if (STATE !== requestedDataset) return;
    const merged = {{ ...loadTriage(), ...(d.decisions || {{}}) }};
    localStorage.setItem(triageKey(), JSON.stringify(merged));
    renderAlerts();
  }} catch {{}}
}}

// Tabs
const guidance = {{
  "overview": "See which accounts to review first.",
  "upload": "Choose a CSV, check the columns, then run the analysis.",
  "sar": "Search by account or warning sign. Select a linked account to see its network and record a decision.",
  "graph": "Select an account to see its connections. Drag to move and scroll to zoom.",
  "forensics": "Look for unusual amounts, timing and transfers that return to their starting account.",
  "scorer": "Try a preset or edit the details to see how the risk score changes.",
  "sql": "Choose a saved query or write a read-only query for the current dataset.",
  "benchmarks": "Compare model performance on labeled data. These results do not predict future accuracy."
}};
function goToView(key) {{
  document.querySelector('[data-tab="' + key + '"]').click();
}}
function openQueue(tier = '', account = '') {{
  document.getElementById('alert-tier').value = tier;
  document.getElementById('alert-search').value = account;
  renderAlerts();
  goToView('sar');
}}
function renderOverview() {{
  const alerts = STATE.alerts || [];
  const priority = document.getElementById('priority');
  priority.replaceChildren();
  const levels = {{CRITICAL:'#ff8491',HIGH:'#fac16d',MEDIUM:'#75c6ff',LOW:'#8297ad'}};
  const readable = v => v.charAt(0) + v.slice(1).toLowerCase().replaceAll('_',' ');
  const reasons = {{
    CIRCULAR_CYCLE_DETECTED:'Money returned to the starting account',
    SHARED_EMULATOR_CLUSTER:'Accounts share a simulated device',
    DORMANT_BUST_OUT_SPIKE:'Activity jumped after a quiet period',
    RAPID_PASS_THROUGH_MULE:'Money moved out quickly after arriving',
    STRUCTURING_BELOW_THRESHOLD:'Repeated payments below the reporting limit',
    HIGH_GNN_RISK_NEIGHBORHOOD:'Connected to other high-risk accounts',
    ANOMALOUS_GRAPH_TOPOLOGY:'Unusual pattern of account connections'
  }};
  if (!alerts.length) priority.textContent = 'No alerts in this dataset.';
  [...alerts].sort((a,b)=>b.risk-a.risk).slice(0,5).forEach(a=>{{
    const row = document.createElement('button');
    row.className = 'account';
    const reason = a.reasons?.[0] || 'Review account activity';
    row.innerHTML = '<span><b></b><small></small></span><span class="pill"></span><strong></strong><em aria-hidden="true">›</em>';
    row.querySelector('b').textContent = a.account_id;
    row.querySelector('small').textContent = reasons[reason] || readable(reason);
    const pill = row.querySelector('.pill');
    pill.textContent = readable(a.tier);
    pill.classList.add('tier-' + a.tier);
    row.querySelector('strong').textContent = a.risk.toFixed(1);
    row.onclick = () => openQueue('', a.account_id);
    priority.append(row);
  }});
  const distribution = document.getElementById('distribution');
  distribution.replaceChildren();
  document.getElementById('total').textContent = alerts.length.toLocaleString();
  const segments = [];
  let offset = 0;
  for (const [tier,color] of Object.entries(levels)) {{
    const count = alerts.filter(a=>a.tier===tier).length;
    const end = offset + 100 * count / (alerts.length || 1);
    if (count) segments.push(color+' '+offset+'% '+end+'%');
    offset = end;
    const button = document.createElement('button');
    button.className = 'risk-line';
    button.innerHTML = '<i style="background:'+color+'"></i>'+readable(tier)+'<b>'+count.toLocaleString()+'</b> ›';
    button.onclick = () => openQueue(tier);
    distribution.append(button);
  }}
  document.querySelector('.wheel').style.background = segments.length ? 'conic-gradient('+segments.join(',')+')' : 'var(--border)';
}}
document.addEventListener('click',event=>{{
  if (!event.target.closest('summary')) document.querySelector('.exports').open = false;
}});
document.addEventListener('keydown',event=>{{
  if (event.key === 'Escape') document.querySelector('.exports').open = false;
}});
document.getElementById('dropzone').onkeydown = e=>{{
  if (e.key==='Enter' || e.key===' ') {{
    e.preventDefault();
    document.getElementById('csv-file').click();
  }}
}};

document.querySelectorAll('.tab').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    btn.classList.add('active');
    document.querySelectorAll('.tab').forEach(b => b.setAttribute('aria-current',String(b===btn)));
    document.getElementById('view-title').textContent = btn.textContent;
    document.getElementById('view-help').textContent = guidance[btn.dataset.tab];
    document.getElementById('import-action').hidden = btn.dataset.tab === 'upload';
    btn.scrollIntoView({{inline:'nearest',block:'nearest'}});
    window.scrollTo(0,0);
    document.getElementById('view-title').focus({{preventScroll:true}});
    document.getElementById('view-' + btn.dataset.tab).classList.add('active');
    if (btn.dataset.tab === 'graph') resizeGraph();
    if (btn.dataset.tab === 'benchmarks') drawCurves();
    if (btn.dataset.tab === 'forensics') drawForensics();
    if (btn.dataset.tab === 'sql') refreshSchema();
  }};
}});

// --- CSV UPLOAD & REAL ANALYSIS ---
const dz = document.getElementById('dropzone');
const fi = document.getElementById('csv-file');
dz.addEventListener('dragover', e => {{ e.preventDefault(); dz.classList.add('drag'); }});
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => {{ e.preventDefault(); dz.classList.remove('drag'); if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); }});
fi.addEventListener('change', e => {{ if (e.target.files[0]) handleFile(e.target.files[0]); }});

function handleFile(file) {{
  if (file.size > 4200000) {{
    document.getElementById('upload-status').innerHTML = '<div class="alert-box alert-err">File exceeds 4.2 MB limit. Please slice or filter rows first.</div>';
    return;
  }}
  const reader = new FileReader();
  reader.onload = ev => {{
    uploadedCsvText = String(ev.target.result || '');
    usingSample = false;
    uploadedFileName = file.name;
    buildColumnMapper(uploadedCsvText);
    document.getElementById('upload-status').innerHTML = `<div class="alert-box alert-ok">Loaded <b>${{esc(file.name)}}</b> (${{(file.size/1024).toFixed(1)}} KB). Check the columns, then select <b>Analyze transactions</b>.</div>`;
  }};
  reader.readAsText(file);
}}

function parseCSVHeader(line) {{
  const out = []; let cur = '', inQ = false;
  for (let i = 0; i < line.length; i++) {{
    const ch = line[i];
    if (ch === '"') {{ inQ = !inQ; continue; }}
    if (ch === ',' && !inQ) {{ out.push(cur.trim()); cur = ''; continue; }}
    cur += ch;
  }}
  if (cur.trim()) out.push(cur.trim());
  return out.filter(Boolean);
}}
function csvSafe(val) {{
  const s = String(val === null || val === undefined ? '' : val);
  const safe = /^[=+\\-@\\t\\r]/.test(s) ? "'" + s : s;
  return '"' + safe.replace(/"/g, '""') + '"';
}}
function buildColumnMapper(csvText) {{
  const firstLine = (csvText.split(/\\r?\\n/)[0] || '').trim();
  const cols = parseCSVHeader(firstLine);
  const box = document.getElementById('mapper-box');
  let html = '<div class="two-col" style="gap:8px;">';
  MAP_FIELDS.forEach(f => {{
    const guess = cols.find(c => ALIASES[f].includes(c.toLowerCase())) || '';
    const opts = ['<option value="">(auto / none)</option>', ...cols.map(c => `<option value="${{esc(c)}}" ${{c===guess?'selected':''}}>${{esc(c)}}</option>`)].join('');
    html += `<div class="field" style="margin:0"><label style="font-size:11px;color:var(--muted)">${{esc(f)}}</label><select id="map-${{f}}" style="width:100%">${{opts}}</select></div>`;
  }});
  html += '</div>';
  box.innerHTML = html;
  document.getElementById('run-analyze-btn').disabled = false;
}}

async function loadSampleIntoUploader() {{
  document.getElementById('upload-status').innerHTML = '<div class="alert-box alert-ok">Fetching real-format sample CSV from Python backend...</div>';
  try {{
    const r = await fetch('/api/v1/sample-csv');
    if (!r.ok) throw new Error('HTTP ' + r.status);
    uploadedCsvText = await r.text();
    usingSample = true;
    uploadedFileName = 'fraudgraph_sample_transactions.csv';
    buildColumnMapper(uploadedCsvText);
    await runRealAnalysis();
  }} catch (err) {{
    document.getElementById('upload-status').innerHTML = `<div class="alert-box alert-err">Could not fetch sample CSV: ${{err.message}}</div>`;
  }}
}}

async function runRealAnalysis() {{
  if (!uploadedCsvText) return;
  const btn = document.getElementById('run-analyze-btn');
  btn.disabled = true; btn.textContent = 'Analyzing transactions…';
  const mapping = {{}};
  MAP_FIELDS.forEach(f => {{ const el = document.getElementById('map-' + f); if (el && el.value) mapping[f] = el.value; }});
  const thr = +document.getElementById('ana-threshold').value;
  const t0 = performance.now();
  try {{
    const r = await fetch('/api/v1/analyze', {{
      method: 'POST', headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ csv_text: uploadedCsvText, mapping, reporting_threshold: thr }})
    }});
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || ('HTTP ' + r.status));
    const ms = Math.round(performance.now() - t0);
    STATE = {{
      ...data,
      dataset_label: uploadedFileName + ' (' + data.dataset_id + ')',
      colors: {{ normal: '#475569', circular_cycle_detected: '#f43f5e', structuring_below_threshold: '#f59e0b', rapid_pass_through_mule: '#f59e0b', shared_device_cluster: '#a855f7', collusive_refund_cycling: '#06b6d4', dormant_bust_out_spike: '#22c55e', anomalous_graph_topology: '#a855f7', fraud: '#f43f5e' }}
    }};
    hydrateAllViews();
    refreshSchema();
    drawForensics();
    document.getElementById('analyze-summary').innerHTML =
      '<div class="alert-box alert-ok">Analysis complete in ' + ms + ' ms. Your results are ready.</div>';
    goToView('overview');
  }} catch (err) {{
    document.getElementById('analyze-summary').innerHTML = `<div class="alert-box alert-err">Analysis failed: ${{esc(err.message)}}</div>`;
  }} finally {{
    btn.disabled = false; btn.textContent = '3. Analyze transactions';
  }}
}}

function resetBaseline() {{
  fi.value = '';
  document.getElementById('mapper-box').textContent = 'Select a file to check the columns.';
  document.getElementById('run-analyze-btn').disabled = true;
  STATE = JSON.parse(JSON.stringify(BASELINE));
  uploadedCsvText = ''; uploadedFileName = '';
  document.getElementById('analyze-summary').innerHTML = '';
  document.getElementById('upload-status').innerHTML = '<div class="alert-box alert-ok">Demo data restored.</div>';
  hydrateAllViews();
  refreshSchema();
  loadForensics();
  syncServerTriage();
}}

// --- GRAPH EXPLORER ---
const canvas = document.getElementById('net');
const ctx = canvas.getContext('2d');
const tip = document.getElementById('tip');
let activeTypology = 'all', highlightRing = '', highlightCycleSet = null, selectedIdx = null, showInfra = true;
let scale = 1.0, panX = 0, panY = 0, dragging = false, lastX = 0, lastY = 0;

function resizeGraph() {{
  const rect = canvas.parentElement.getBoundingClientRect();
  if (rect.width < 10) return;
  canvas.width = rect.width * window.devicePixelRatio;
  canvas.height = Math.max(590, rect.height) * window.devicePixelRatio;
  ctx.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
  drawGraph();
}}
window.addEventListener('resize', () => {{ resizeGraph(); drawCurves(); }});
function worldToScreen(x, y) {{
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const r = Math.min(w, h) * 0.43 * scale;
  return [w / 2 + panX + x * r, h / 2 + panY + y * r];
}}
function toggleInfra() {{ showInfra = !showInfra; document.getElementById('toggle-infra').textContent = 'Infra: ' + (showInfra ? 'ON' : 'OFF'); drawGraph(); }}
function resetView() {{ scale = 1.0; panX = 0; panY = 0; highlightRing = ''; highlightCycleSet = null; drawGraph(); }}
function nodeColor(n) {{ return STATE.colors[n.typology] || (n.risk >= 80 ? '#f43f5e' : n.risk >= 62 ? '#f59e0b' : n.risk >= 42 ? '#38bdf8' : '#475569'); }}

function drawGraph() {{
  const w = canvas.clientWidth, h = canvas.clientHeight; if (!w) return;
  ctx.clearRect(0, 0, w, h);
  (STATE.edges || []).forEach(e => {{
    if (e.k === 'infra' && !showInfra) return;
    const a = STATE.nodes[e.s], b = STATE.nodes[e.t]; if (!a || !b) return;
    if (activeTypology !== 'all' && a.typology !== activeTypology && b.typology !== activeTypology) return;
    const [x1, y1] = worldToScreen(a.x, a.y), [x2, y2] = worldToScreen(b.x, b.y);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
    if (e.k === 'infra') {{ ctx.setLineDash([4,4]); ctx.strokeStyle = 'rgba(192,132,252,0.45)'; ctx.lineWidth = 1.1; }}
    else {{ ctx.setLineDash([]); ctx.strokeStyle = 'rgba(100,116,139,0.28)'; ctx.lineWidth = 0.85; }}
    ctx.stroke();
  }});
  ctx.setLineDash([]);
  (STATE.nodes || []).forEach((n, idx) => {{
    const show = activeTypology === 'all' || n.typology === activeTypology;
    const inRing = (!highlightRing || n.ring === highlightRing) && (!highlightCycleSet || highlightCycleSet.has(n.id));
    const [x, y] = worldToScreen(n.x, n.y);
    const rad = Math.max(4, Math.min(13, 4 + n.risk * 0.085));
    ctx.globalAlpha = show ? (inRing ? 0.96 : 0.14) : 0.08;
    ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2);
    ctx.fillStyle = nodeColor(n); ctx.fill();
    if (idx === selectedIdx || (highlightRing && n.ring === highlightRing) || (highlightCycleSet && highlightCycleSet.has(n.id))) {{ ctx.strokeStyle = '#f8fafc'; ctx.lineWidth = 2.0; ctx.stroke(); }}
  }});
  ctx.globalAlpha = 1;
}}

function barHTML(lbl, val, col) {{
  return `<div class="bar-row"><div style="display:flex;justify-content:space-between"><span>${{lbl}}</span><b>${{val.toFixed(1)}}%</b></div><div class="bar-bg"><div class="bar-fill" style="width:${{Math.min(100,val)}}%;background:${{col}}"></div></div></div>`;
}}

function inspectNode(idx) {{
  selectedIdx = idx;
  const n = STATE.nodes[idx]; if (!n) return;
  const tr = loadTriage()[n.id] || {{ status: 'OPEN', note: '' }};
  document.getElementById('panel-title').textContent = n.id + ' (' + n.risk + '/100)';
  const pills = (n.reasons || []).map(r => `<span class="pill">${{esc(r)}}</span>`).join('') || '<span class="pill">NORMAL</span>';
  const safeIdAttr = esc(n.id);
  document.getElementById('node-detail').innerHTML =
    `<div style="margin-bottom:8px;color:#e2e8f0"><span class="pill tier-${{esc(n.tier)}}">${{esc(n.tier)}}</span> <span class="pill status-${{esc(tr.status)}}">${{esc(tr.status)}}</span><br/>Ring: <b>${{esc(n.ring || 'N/A')}}</b> &middot; Vol: <b>$${{Math.round(n.vol).toLocaleString()}}</b></div>`
    + barHTML('GraphSAGE / Diffusion', n.gnn, '#22c55e')
    + barHTML('Graph GBDT', n.gbdt, '#f59e0b')
    + barHTML('Unsupervised Graph', n.unsup, '#a855f7')
    + barHTML('SQL Typology Score', n.sql, '#38bdf8')
    + `<div style="margin-top:8px"><div style="font-size:11px;color:#94a3b8;margin-bottom:4px">Reason Codes</div>${{pills}}</div>`
    + `<div style="margin-top:10px;border-top:1px solid var(--border);padding-top:8px"><div style="font-size:11px;color:#94a3b8;margin-bottom:5px">Analyst Triage &amp; Drilldown</div>`
    + `<div style="display:flex;gap:4px;flex-wrap:wrap" id="triage-btns">`
    + `<button class="btn" data-act="CONFIRMED_FRAUD">Fraud</button>`
    + `<button class="btn" data-act="ESCALATED_SAR">Escalate SAR</button>`
    + `<button class="btn" data-act="FALSE_POSITIVE">False Pos</button>`
    + `<button class="btn" id="btn-live-tx">Live Transactions</button>`
    + `</div><div id="live-tx-box" style="margin-top:8px;font-size:11px;color:var(--muted)"></div></div>`;
  document.querySelectorAll('#triage-btns [data-act]').forEach(b => b.onclick = () => setTriage(n.id, b.dataset.act));
  document.getElementById('btn-live-tx').onclick = async () => {{
    const box = document.getElementById('live-tx-box');
    box.textContent = 'Loading transactions from SQLite...';
    try {{
      const u = '/api/v1/accounts/' + encodeURIComponent(n.id) + (STATE.dataset_id ? '?dataset_id=' + encodeURIComponent(STATE.dataset_id) : '');
      const r = await fetch(u); const d = await r.json();
      if (!r.ok) throw new Error(d.detail || ('HTTP ' + r.status));
      box.innerHTML = (d.recent_transactions || []).slice(0, 6).map(t => `<div style="border-bottom:1px solid var(--border);padding:3px 0"><b>${{esc(t.tx_type)}}</b> $${{Number(t.amount).toLocaleString()}} &middot; ${{esc(t.src_account_id)}} &rarr; ${{esc(t.dst_account_id || t.merchant_id || 'EXT')}}</div>`).join('') || 'No transactions found.';
    }} catch (err) {{ box.innerHTML = `<span style="color:#fda4af">${{esc(err.message)}}</span>`; }}
  }};
  drawGraph();
}}

canvas.addEventListener('mousedown', e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
canvas.addEventListener('mousemove', e => {{
  const rect = canvas.getBoundingClientRect(); const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  if (dragging) {{ panX += e.clientX - lastX; panY += e.clientY - lastY; lastX = e.clientX; lastY = e.clientY; drawGraph(); return; }}
  let hit = null, bestD = 14;
  STATE.nodes.forEach(n => {{ const [x,y] = worldToScreen(n.x,n.y); const d = Math.hypot(mx-x,my-y); if (d<bestD){{bestD=d;hit=n;}} }});
  if (hit) {{ tip.style.display='block'; tip.style.left=(mx+14)+'px'; tip.style.top=(my+12)+'px'; tip.innerHTML=`<b>${{esc(hit.id)}}</b> &middot; ${{hit.risk}}/100<br/>${{esc(hit.tier)}} &middot; Ring: ${{esc(hit.ring||'N/A')}}`; }}
  else tip.style.display='none';
}});
canvas.addEventListener('wheel', e => {{ e.preventDefault(); scale = Math.max(0.45, Math.min(4.2, scale * (e.deltaY < 0 ? 1.12 : 0.89))); drawGraph(); }});
canvas.addEventListener('click', e => {{
  const rect = canvas.getBoundingClientRect(); const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let best = null, bestD = 16;
  STATE.nodes.forEach((n,idx) => {{ const [x,y] = worldToScreen(n.x,n.y); const d = Math.hypot(mx-x,my-y); if (d<bestD){{bestD=d;best=idx;}} }});
  if (best !== null) inspectNode(best);
}});
document.getElementById('node-search').addEventListener('keydown', e => {{
  if (e.key !== 'Enter') return;
  const q = e.target.value.trim().toUpperCase();
  const idx = STATE.nodes.findIndex(n => n.id.toUpperCase().includes(q));
  if (idx >= 0) {{ highlightRing = STATE.nodes[idx].ring; inspectNode(idx); }}
}});

// --- LIVE SQL CONSOLE ---
async function refreshSchema() {{
  const requestedDataset = STATE;
  const el = document.getElementById('schema-list');
  document.getElementById('sql-db-lbl').textContent = 'DB: ' + (STATE.dataset_id || 'default');
  try {{
    const url = '/api/v1/schema' + (STATE.dataset_id ? ('?dataset_id=' + encodeURIComponent(STATE.dataset_id)) : '');
    const r = await fetch(url);
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const d = await r.json();
    if (STATE !== requestedDataset) return;
    el.innerHTML = d.objects.map(o => `<div style="margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid var(--border)"><b>${{o.name}}</b> <span class="pill">${{o.type}}${{o.row_count!==null? ' ('+o.row_count.toLocaleString()+')':''}}</span><div style="font-size:10.5px;margin-top:2px">${{o.columns.slice(0,8).join(', ')}}${{o.columns.length>8?'...':''}}</div></div>`).join('');
  }} catch {{
    el.innerHTML = 'Connect to FastAPI server to inspect live SQLite schema.';
  }}
}}

document.getElementById('sql-editor').addEventListener('keydown', e => {{
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {{ e.preventDefault(); executeLiveSQL(); }}
}});
async function explainLiveSQL() {{
  const q = document.getElementById('sql-editor').value;
  const st = document.getElementById('sql-status');
  const thead = document.querySelector('#sql-results thead');
  const tbody = document.querySelector('#sql-results tbody');
  try {{
    const r = await fetch('/api/v1/sql/explain', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify({{ query: q, dataset_id: STATE.dataset_id || null, csv_text: STATE.dataset_id ? uploadedCsvText : null }}) }});
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || ('HTTP ' + r.status));
    st.innerHTML = `<span style="color:#7dd3fc">&#10003; SQLite Query Plan (<code>${{esc(d.database)}}</code>)</span>`;
    const cols = Object.keys(d.plan[0] || {{ detail: '' }});
    thead.innerHTML = '<tr>' + cols.map(c => `<th>${{esc(c)}}</th>`).join('') + '</tr>';
    tbody.innerHTML = d.plan.map(row => '<tr>' + cols.map(c => `<td>${{esc(row[c])}}</td>`).join('') + '</tr>').join('');
  }} catch (err) {{
    st.innerHTML = `<span style="color:#fda4af">&#10007; ${{esc(err.message)}}</span>`;
  }}
}}
async function executeLiveSQL() {{
  const q = document.getElementById('sql-editor').value;
  const st = document.getElementById('sql-status');
  const thead = document.querySelector('#sql-results thead');
  const tbody = document.querySelector('#sql-results tbody');
  st.textContent = 'Executing query against SQLite...';
  const t0 = performance.now();
  try {{
    const body = {{ query: q, dataset_id: STATE.dataset_id || null, csv_text: STATE.dataset_id ? uploadedCsvText : null, limit: 100 }};
    const r = await fetch('/api/v1/sql', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(body) }});
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || ('HTTP ' + r.status));
    const ms = Math.round(performance.now() - t0);
    st.innerHTML = `<span style="color:#86efac">&#10003; Returned <b>${{d.row_count}}</b> rows in <b>${{ms}} ms</b> from SQLite (<code>${{esc(d.database)}}</code>)</span>`;
    if (!d.rows.length) {{ thead.innerHTML = ''; tbody.innerHTML = '<tr><td>Query returned 0 rows.</td></tr>'; return; }}
    thead.innerHTML = '<tr>' + d.columns.map(c => `<th>${{esc(c)}}</th>`).join('') + '</tr>';
    tbody.innerHTML = d.rows.map(row => '<tr>' + d.columns.map(c => `<td>${{esc(row[c])}}</td>`).join('') + '</tr>').join('');
  }} catch (err) {{
    st.innerHTML = `<span style="color:#fda4af">&#10007; ${{esc(err.message)}}</span>`;
  }}
}}

function renderTemplates() {{
  const box = document.getElementById('sql-templates');
  box.innerHTML = '';
  (STATE.sql_workbench || []).forEach(q => {{
    const b = document.createElement('button'); b.className = 'btn'; b.style.justifyContent = 'space-between';
    b.innerHTML = `<span>${{q.name}}</span><span style="color:var(--muted)">${{q.total_rows}}</span>`;
    b.onclick = () => {{ document.getElementById('sql-editor').value = q.sql; executeLiveSQL(); }};
    box.appendChild(b);
  }});
}}

// --- LIVE RISK SCORER (calls real Python POST /api/v1/score) ---
function applyPreset(p) {{
  const map = {{
    normal: [85,'card',14,0,1,0.05,1,0.12,0.04,0,false,false,false],
    smurf: [9450,'ach',23,4,2,0.70,2,0.45,0.65,5,false,false,false],
    cycle: [8200,'wire',2,1,2,0.95,1,0.40,0.78,2,true,false,true],
    mule: [9100,'cashout',1,3,2,0.98,1,0.55,0.72,7,true,false,false],
    bustout: [6400,'cashout',3,0,5,0.85,18,0.95,0.82,1,true,true,false]
  }}[p];
  ['sc-amount','sc-type','sc-hour','sc-struct','sc-shared','sc-pt','sc-dorm','sc-util','sc-nbr','sc-in'].forEach((id,i) => document.getElementById(id).value = map[i]);
  document.getElementById('sc-intl').checked = map[10];
  document.getElementById('sc-emu').checked = map[11];
  document.getElementById('sc-cyc').checked = map[12];
  scheduleScore();
}}
function scheduleScore() {{ clearTimeout(scoreTimer); scoreTimer = setTimeout(callLiveScorer, 90); }}
async function callLiveScorer() {{
  const payload = {{
    amount: +document.getElementById('sc-amount').value,
    tx_type: document.getElementById('sc-type').value,
    hour_of_day: +document.getElementById('sc-hour').value,
    structuring_24h_count: +document.getElementById('sc-struct').value,
    device_shared_accounts: +document.getElementById('sc-shared').value,
    pass_through_ratio: +document.getElementById('sc-pt').value,
    dormancy_days_before_tx: +document.getElementById('sc-dorm').value,
    credit_utilization_24h: +document.getElementById('sc-util').value,
    neighbor_avg_risk: +document.getElementById('sc-nbr').value,
    unique_in_senders_24h: +document.getElementById('sc-in').value,
    is_international: document.getElementById('sc-intl').checked,
    device_is_emulator: document.getElementById('sc-emu').checked,
    in_directed_cycle: document.getElementById('sc-cyc').checked
  }};
  document.getElementById('lbl-amt').textContent = '$' + payload.amount.toLocaleString();
  document.getElementById('lbl-hour').textContent = payload.hour_of_day;
  document.getElementById('lbl-struct').textContent = payload.structuring_24h_count;
  document.getElementById('lbl-shared').textContent = payload.device_shared_accounts;
  document.getElementById('lbl-pt').textContent = payload.pass_through_ratio.toFixed(2);
  document.getElementById('lbl-dorm').textContent = payload.dormancy_days_before_tx;
  document.getElementById('lbl-util').textContent = payload.credit_utilization_24h.toFixed(2);
  document.getElementById('lbl-nbr').textContent = payload.neighbor_avg_risk.toFixed(2);
  document.getElementById('lbl-in').textContent = payload.unique_in_senders_24h;
  document.getElementById('sc-curl').textContent = 'curl -X POST ' + location.origin + '/api/v1/score -H "Content-Type: application/json" -d \\'' + JSON.stringify(payload) + '\\'';
  const t0 = performance.now();
  try {{
    const r = await fetch('/api/v1/score', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(payload) }});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const res = await r.json();
    const ms = Math.round(performance.now() - t0);
    renderScore(res, `Python FastAPI /api/v1/score (${{ms}} ms)`);
  }} catch {{
    document.getElementById('sc-source').textContent = 'API unreachable (start FastAPI server)';
  }}
}}
function renderScore(res, sourceLabel) {{
  const col = res.risk_tier === 'CRITICAL' ? '#f43f5e' : res.risk_tier === 'HIGH' ? '#f59e0b' : res.risk_tier === 'MEDIUM' ? '#38bdf8' : '#94a3b8';
  const g = document.getElementById('sc-gauge'); g.textContent = res.risk_score.toFixed(1); g.style.color = col;
  const tb = document.getElementById('sc-tier'); tb.textContent = res.risk_tier; tb.className = 'pill tier-' + res.risk_tier;
  document.getElementById('sc-action').textContent = res.recommended_action;
  document.getElementById('sc-source').textContent = sourceLabel;
  document.getElementById('sc-bars').innerHTML =
    barHTML('GNN Message Passing', res.signals.gnn_message_passing * 100, '#22c55e')
    + barHTML('Graph Topology / Infra', res.signals.graph_topology * 100, '#f59e0b')
    + barHTML('SQL Behavioral Rules', res.signals.sql_behavioral * 100, '#38bdf8')
    + barHTML('Unsupervised Anomaly', res.signals.unsupervised_anomaly * 100, '#a855f7');
  document.getElementById('sc-reasons').innerHTML = res.reason_codes.map(r => `<span class="pill">${{r}}</span>`).join('');
}}

// --- CURVES / BENCHMARKS / ALERTS / HYDRATE ---
function drawLinePlot(canvasId, xKey, yKey, xLbl, yLbl, diag) {{
  const cv = document.getElementById(canvasId); if (!cv || !cv.clientWidth) return;
  const c = cv.getContext('2d'); cv.width = cv.clientWidth * window.devicePixelRatio; cv.height = 270 * window.devicePixelRatio;
  c.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
  const w = cv.clientWidth, h = 270, pad = 38; c.clearRect(0, 0, w, h);
  c.strokeStyle = '#1e293b'; c.lineWidth = 1;
  for (let i=0;i<=4;i++){{ const gx=pad+(w-pad-16)*i/4, gy=16+(h-pad-16)*i/4; c.beginPath();c.moveTo(gx,16);c.lineTo(gx,h-pad);c.stroke();c.beginPath();c.moveTo(pad,gy);c.lineTo(w-16,gy);c.stroke(); }}
  if (diag) {{ c.setLineDash([4,4]); c.strokeStyle='#475569'; c.beginPath(); c.moveTo(pad,h-pad); c.lineTo(w-16,16); c.stroke(); c.setLineDash([]); }}
  Object.entries(STATE.curves || {{}}).forEach(([name, cd]) => {{
    c.beginPath(); c.strokeStyle = CURVE_COLORS[name] || '#cbd5e1'; c.lineWidth = name.includes('Hybrid') ? 2.6 : 1.5;
    (cd[xKey] || []).forEach((xv, i) => {{ const px = pad + xv*(w-pad-16), py = (h-pad) - cd[yKey][i]*(h-pad-16); if(i===0)c.moveTo(px,py); else c.lineTo(px,py); }});
    c.stroke();
  }});
  c.fillStyle = '#94a3b8'; c.font = '11px system-ui'; c.fillText(xLbl, w/2-20, h-10); c.fillText(yLbl, 6, 14);
}}
function drawCurves() {{ drawLinePlot('roc-canvas','fpr','tpr','FPR','TPR',true); drawLinePlot('pr-canvas','recall','precision','Recall','Prec',false); }}

function reviewAccount(index) {{
  goToView('graph');
  document.querySelector('#filters button').click();
  resetView();
  inspectNode(index);
  document.getElementById('panel-title').scrollIntoView({{block:'nearest'}});
}}
function renderAlerts() {{
  const q = (document.getElementById('alert-search').value || '').trim().toLowerCase();
  const tier = document.getElementById('alert-tier').value;
  const triage = loadTriage();
  const rows = (STATE.alerts || []).filter(a => (!tier || a.tier===tier) && (!q || a.account_id.toLowerCase().includes(q) || String(a.ring || '').toLowerCase().includes(q) || a.reasons.join(' ').toLowerCase().includes(q)));
  document.getElementById('queue-count').textContent = rows.length ? 'Showing ' + Math.min(rows.length,120) + ' of ' + rows.length + ' matching alerts' : 'No matching alerts. Try another account or risk level.';
  document.querySelector('#alerts-table tbody').innerHTML = rows.slice(0, 120).map(a => {{
    const st = triage[a.account_id]?.status || 'OPEN';
    const index = STATE.nodes.findIndex(n => n.id === a.account_id);
    const name = index < 0 ? esc(a.account_id) : '<button class="link" onclick="reviewAccount('+index+')">'+esc(a.account_id)+' ↗</button>';
    return `<tr><td><b>${{name}}</b></td><td>${{esc(a.ring||'-')}}</td><td><b>${{a.risk.toFixed(1)}}</b></td><td><span class="pill tier-${{esc(a.tier)}}">${{esc(a.tier)}}</span></td><td><span class="pill status-${{esc(st)}}">${{esc(st)}}</span></td><td>${{a.gnn}}%</td><td>${{a.gbdt}}%</td><td>${{a.unsup}}%</td><td>${{a.sql}}%</td><td>$${{Math.round(a.vol).toLocaleString()}}</td><td>${{a.reasons.slice(0,2).map(r=>`<span class="pill">${{esc(r)}}</span>`).join('')}}</td></tr>`;
  }}).join('');
}}

function hydrateAllViews() {{
  activeTypology = 'all';
  selectedIdx = null;
  resetView();
  document.getElementById('node-search').value = '';
  document.getElementById('panel-title').textContent = 'Account details';
  document.getElementById('node-detail').textContent = 'Select an account to see warning signs and record your decision.';
  renderOverview();
  document.getElementById('alert-tier').value = '';
  document.getElementById('alert-search').value = '';
  document.getElementById('ds-badge').textContent = !STATE.dataset_id ? 'Demo data' : usingSample ? 'Sample data' : 'File · ' + uploadedFileName;
  const s = STATE.summary || {{}};
  document.getElementById('kpi-acc').textContent = (s.num_accounts || 0).toLocaleString();
  document.getElementById('kpi-tx').textContent = (s.num_transactions || 0).toLocaleString() + ' transactions';
  const crit = (STATE.alerts || []).filter(a => a.tier === 'CRITICAL' || a.tier === 'HIGH').length;
  document.getElementById('kpi-crit').textContent = crit;
  document.getElementById('kpi-cycles').textContent = 'Of ' + (STATE.alerts || []).length + ' alerts in the queue';
  document.getElementById('kpi-rings').textContent = s.detected_candidate_rings ?? (STATE.rings || []).length;
  const hM = STATE.models?.['FraudGraph Hybrid Ensemble'] || STATE.models?.['Hybrid Ensemble'];
  document.getElementById('kpi-pr').textContent = hM ? hM.pr_auc.toFixed(3) : 'N/A';
  document.getElementById('kpi-pr-sub').textContent = hM ? 'Labeled holdout test' : 'Unsupervised mode (no labels)';

  const filterBox = document.getElementById('filters'); filterBox.innerHTML = '';
  const typs = ['all', ...new Set((STATE.nodes || []).map(n => n.typology).filter(t => t && t !== 'normal'))].slice(0, 6);
  typs.forEach(t => {{
    const b = document.createElement('button'); b.className = 'btn' + (t==='all'?' active':'');
    b.textContent = t === 'all' ? 'All' : t.replace(/_/g,' ');
    b.onclick = () => {{ activeTypology = t; highlightRing=''; filterBox.querySelectorAll('.btn').forEach(x=>x.classList.remove('active')); b.classList.add('active'); drawGraph(); }};
    filterBox.appendChild(b);
  }});
  const leg = document.getElementById('legend'); leg.innerHTML = Object.entries(STATE.colors || {{}}).slice(0, 6).map(([k,c]) => `<span><i class="dot" style="background:${{c}}"></i>${{k.replace(/_/g,' ')}}</span>`).join('');
  const rBody = document.querySelector('#ring-table tbody'); rBody.innerHTML = '';
  (STATE.rings || []).forEach(r => {{
    const tr = document.createElement('tr'); tr.innerHTML = `<td><b>${{r.detected_ring_id}}</b></td><td>${{r.size}}</td><td>${{r.avg_risk_score}}</td><td>$${{Math.round(r.internal_volume_usd).toLocaleString()}}</td>`;
    tr.onclick = () => {{ highlightRing = (highlightRing===r.detected_ring_id?'':r.detected_ring_id); drawGraph(); }};
    rBody.appendChild(tr);
  }});
  document.getElementById('sar-cards').innerHTML = (STATE.rings || []).slice(0, 12).map(r =>
    `<div class="card" style="background:var(--panel-2)"><div style="display:flex;justify-content:space-between"><b>${{r.detected_ring_id}}</b><span class="pill tier-CRITICAL">Max ${{r.max_risk_score}}</span></div><div style="font-size:12px;color:var(--muted);margin:5px 0">${{r.size}} accounts &middot; ${{r.internal_tx_edges}} tx &middot; ${{r.internal_infra_edges}} infra &middot; $${{Math.round(r.internal_volume_usd).toLocaleString()}}</div><div style="font-size:11px">Top: <b>${{(r.member_accounts||[]).slice(0,3).map(esc).join(', ')}}</b></div></div>`
  ).join('');

  const bBody = document.querySelector('#bench-table tbody'); bBody.innerHTML = '';
  const modelEntries = Object.entries(STATE.models || {{}});
  if (!modelEntries.length) {{
    bBody.innerHTML = '<tr><td colspan="9" style="color:var(--muted)">No ground-truth fraud labels present in this uploaded dataset — running live Unsupervised Graph Anomaly + SQL Typology mode.</td></tr>';
  }} else {{
    modelEntries.forEach(([name, m]) => {{
      const ci = m.pr_auc_ci95 ? `[${{m.pr_auc_ci95[0].toFixed(3)}}, ${{m.pr_auc_ci95[1].toFixed(3)}}]` : '-';
      bBody.innerHTML += `<tr><td><b>${{name}}</b></td><td>${{m.roc_auc.toFixed(4)}}</td><td style="color:#fda4af"><b>${{m.pr_auc.toFixed(4)}}</b></td><td style="color:#94a3b8">${{ci}}</td><td><b>${{m.f1.toFixed(4)}}</b></td><td>${{m.precision.toFixed(4)}}</td><td>${{m.recall.toFixed(4)}}</td><td>${{(m.precision_at_50||m.precision_at_25||0).toFixed(4)}}</td><td>${{(m.recall_at_50||m.recall_at_25||0).toFixed(4)}}</td></tr>`;
    }});
  }}
  document.getElementById('ablation-bars').innerHTML = (STATE.ablation || []).map(a => barHTML(`${{a.stage}} (${{a.features}} feats)`, a.pr_auc * 100, '#38bdf8')).join('') || '<div style="font-size:12px;color:var(--muted)">Available on labeled benchmark runs.</div>';
  const feats = STATE.features || []; const maxImp = Math.max(...feats.map(f=>f.importance), 0.001);
  document.getElementById('feat-bars').innerHTML = feats.slice(0,10).map(f => `<div class="bar-row"><div style="display:flex;justify-content:space-between"><span>${{f.feature}}</span><b>${{f.importance.toFixed(4)}}</b></div><div class="bar-bg"><div class="bar-fill" style="width:${{(f.importance/maxImp)*100}}%;background:${{f.feature.startsWith('graph_')?'#f59e0b':f.feature.startsWith('sql_')?'#22c55e':'#38bdf8'}}"></div></div></div>`).join('') || '<div style="font-size:12px;color:var(--muted)">Available on supervised runs.</div>';

  renderTemplates();
  renderAlerts();
  drawGraph();
  drawCurves();
}}

function download(name, text, mime) {{ const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], {{type:mime}})); a.download = name; a.click(); URL.revokeObjectURL(a.href); }}
function exportAlertsCSV() {{
  const tr = loadTriage();
  const hdr = 'account_id,ring,risk_score,risk_tier,triage_status,gnn_pct,gbdt_pct,unsup_pct,sql_pct,volume_usd,reasons';
  const lines = (STATE.alerts || []).map(a => [csvSafe(a.account_id),csvSafe(a.ring),a.risk,csvSafe(a.tier),csvSafe(tr[a.account_id]?.status||'OPEN'),a.gnn,a.gbdt,a.unsup,a.sql,a.vol,csvSafe(a.reasons.join('|'))].join(','));
  download('fraudgraph_alerts.csv', [hdr, ...lines].join('\\n'), 'text/csv');
}}
function exportSARJSON() {{ download('fraudgraph_sar_packets.json', JSON.stringify({{ dataset: STATE.dataset_label, triage: loadTriage(), rings: STATE.rings }}, null, 2), 'application/json'); }}

function drawForensics() {{
  const f = STATE.forensics || {{}};
  // 1. Benford's Law chart
  const b = f.benford || {{ digits: [] }};
  const bBadge = document.getElementById('benford-badge');
  if (bBadge && b.conformity) {{
    bBadge.textContent = `MAD ${{b.mad}} · ${{b.conformity.replace(/_/g,' ')}}`;
    bBadge.className = 'pill ' + (b.mad <= 0.012 ? 'status-FALSE_POSITIVE' : 'tier-CRITICAL');
  }}
  const bv = document.getElementById('benford-canvas');
  if (bv && bv.clientWidth && b.digits.length) {{
    const c = bv.getContext('2d'); bv.width = bv.clientWidth * window.devicePixelRatio; bv.height = 270 * window.devicePixelRatio;
    c.setTransform(window.devicePixelRatio,0,0,window.devicePixelRatio,0,0);
    const w = bv.clientWidth, h = 270, pad = 34, maxP = Math.max(...b.digits.map(d => Math.max(d.observed_pct, d.expected_pct)), 32);
    c.clearRect(0,0,w,h);
    const slot = (w - pad - 16) / 9;
    b.digits.forEach((d, i) => {{
      const x0 = pad + i * slot + 4;
      const bw = Math.max(6, slot * 0.36);
      const ho = (d.observed_pct / maxP) * (h - pad - 24);
      const he = (d.expected_pct / maxP) * (h - pad - 24);
      c.fillStyle = '#38bdf8'; c.fillRect(x0, h - pad - ho, bw, ho);
      c.fillStyle = '#f43f5e'; c.fillRect(x0 + bw + 2, h - pad - he, bw, he);
      c.fillStyle = '#94a3b8'; c.font = '11px system-ui'; c.fillText(String(d.digit), x0 + bw - 2, h - 14);
    }});
    c.fillStyle = '#38bdf8'; c.fillRect(w - 150, 12, 9, 9); c.fillStyle = '#cbd5e1'; c.fillText('Observed %', w - 136, 20);
    c.fillStyle = '#f43f5e'; c.fillRect(w - 150, 26, 9, 9); c.fillStyle = '#cbd5e1'; c.fillText('Benford %', w - 136, 34);
  }}
  // 2. Amount Histogram
  const hist = f.amount_histogram || [];
  const hv = document.getElementById('hist-canvas');
  if (hv && hv.clientWidth && hist.length) {{
    const c = hv.getContext('2d'); hv.width = hv.clientWidth * window.devicePixelRatio; hv.height = 270 * window.devicePixelRatio;
    c.setTransform(window.devicePixelRatio,0,0,window.devicePixelRatio,0,0);
    const w = hv.clientWidth, h = 270, pad = 34, maxC = Math.max(...hist.map(x => x.count), 1);
    c.clearRect(0,0,w,h);
    const slot = (w - pad - 14) / hist.length;
    hist.forEach((bkt, i) => {{
      const x0 = pad + i * slot + 2;
      const bh = (bkt.count / maxC) * (h - pad - 24);
      c.fillStyle = bkt.is_structuring_band ? '#f43f5e' : '#334155';
      c.fillRect(x0, h - pad - bh, Math.max(3, slot - 4), bh);
      if (i % 3 === 0) {{ c.fillStyle = '#94a3b8'; c.font = '10px system-ui'; c.fillText(bkt.label, x0, h - 12); }}
    }});
  }}
  // 3. Daily Timeline
  const tl = f.daily_timeline || [];
  const tv = document.getElementById('timeline-canvas');
  if (tv && tv.clientWidth && tl.length) {{
    const c = tv.getContext('2d'); tv.width = tv.clientWidth * window.devicePixelRatio; tv.height = 270 * window.devicePixelRatio;
    c.setTransform(window.devicePixelRatio,0,0,window.devicePixelRatio,0,0);
    const w = tv.clientWidth, h = 270, pad = 42, maxV = Math.max(...tl.map(x => x.total_volume), 1);
    c.clearRect(0,0,w,h);
    const slot = (w - pad - 16) / tl.length;
    tl.forEach((d, i) => {{
      const x0 = pad + i * slot + 2, bw = Math.max(3, slot - 4);
      const ht = (d.total_volume / maxV) * (h - pad - 24);
      const hh = (d.high_risk_volume / maxV) * (h - pad - 24);
      c.fillStyle = '#334155'; c.fillRect(x0, h - pad - ht, bw, ht);
      c.fillStyle = '#f43f5e'; c.fillRect(x0, h - pad - hh, bw, hh);
      if (i % Math.max(1, Math.floor(tl.length / 10)) === 0) {{ c.fillStyle = '#94a3b8'; c.font = '10px system-ui'; c.fillText('D'+d.day, x0, h - 12); }}
    }});
    c.fillStyle = '#cbd5e1'; c.font = '11px system-ui'; c.fillText('Gray: Total Vol · Red: High-Risk (≥62)', pad, 18);
  }}
  // 4. Detected Cycles Table (clickable to isolate exact cycle path in Network Graph)
  const cycs = STATE.cycles || [];
  const cyBody = document.querySelector('#cycles-table tbody');
  if (cycs.length) {{
    cyBody.innerHTML = cycs.map((cy, idx) => `<tr style="cursor:pointer" data-cidx="${{idx}}"><td><b>${{esc(cy.cycle_id)}}</b></td><td>${{cy.hops}}</td><td style="font-family:monospace;font-size:11px">${{cy.path.map(esc).join(' &rarr; ')}}</td><td>$${{Math.round(cy.total_volume_usd).toLocaleString()}}</td><td>${{cy.duration_hours}}</td></tr>`).join('');
    cyBody.querySelectorAll('tr[data-cidx]').forEach(tr => {{
      tr.onclick = () => {{
        const cy = cycs[+tr.dataset.cidx];
        highlightRing = ''; highlightCycleSet = new Set(cy.path);
        document.querySelector('.tab[data-tab="graph"]').click();
        drawGraph();
      }};
    }});
  }} else {{
    cyBody.innerHTML = '<tr><td colspan="5" style="color:var(--muted)">No 3–5 hop directed round-trip cycles detected.</td></tr>';
  }}
}}

function printSARReport() {{
  const s = STATE.summary || {{}}, tr = loadTriage();
  const topAlerts = (STATE.alerts || []).slice(0, 15).map(a => `<tr><td>${{esc(a.account_id)}}</td><td>${{esc(a.ring||'-')}}</td><td>${{a.risk.toFixed(1)}}</td><td>${{esc(a.tier)}}</td><td>${{esc(tr[a.account_id]?.status||'OPEN')}}</td><td>$${{Math.round(a.vol).toLocaleString()}}</td><td>${{esc(a.reasons.join(', '))}}</td></tr>`).join('');
  const win = window.open('', '_blank');
  if (!win) return;
  win.document.write(`<html><head><title>FraudGraph AI SAR Report</title><style>body{{font-family:system-ui,sans-serif;padding:24px;color:#0f172a}}table{{width:100%;border-collapse:collapse;font-size:12px}}th,td{{border:1px solid #cbd5e1;padding:6px;text-align:left}}th{{background:#f1f5f9}}</style></head><body><h1>FraudGraph AI — SAR Case Report</h1><p><b>Dataset:</b> ${{esc(STATE.dataset_label)}} &middot; <b>Generated:</b> ${{new Date().toISOString()}}</p><p><b>Accounts:</b> ${{s.num_accounts}} &middot; <b>Transactions:</b> ${{s.num_transactions}} &middot; <b>Rings:</b> ${{s.detected_candidate_rings}} &middot; <b>Benford MAD:</b> ${{STATE.forensics?.benford?.mad ?? 'N/A'}} (${{esc(STATE.forensics?.benford?.conformity || '')}})</p><h2>Priority Alerts</h2><table><thead><tr><th>Account</th><th>Ring</th><th>Risk</th><th>Tier</th><th>Triage</th><th>Volume</th><th>Reason Codes</th></tr></thead><tbody>${{topAlerts}}</tbody></table></body></html>`);
  win.document.close(); win.print();
}}

async function loadForensics() {{
  const requestedDataset = STATE;
  try {{
    const url = '/api/v1/forensics' + (STATE.dataset_id ? '?dataset_id=' + encodeURIComponent(STATE.dataset_id) : '');
    const r = await fetch(url); if (!r.ok) return;
    const d = await r.json();
    if (STATE !== requestedDataset) return;
    STATE.forensics = {{ benford: d.benford, daily_timeline: d.daily_timeline, amount_histogram: d.amount_histogram }};
    STATE.cycles = d.cycles || [];
    drawForensics();
  }} catch {{}}
}}

// Health check & boot
fetch('/health').then(r => r.ok ? r.json() : null).then(d => {{
  if (!d || d.status !== 'ok') throw new Error('Unavailable');
  if (d && d.status === 'ok') {{
    apiOnline = true;
    const b = document.getElementById('mode-badge');
    b.className = 'badge live';
    b.textContent = '● Connected';
    b.title = 'API ' + d.version + ' · Python ' + d.python + ' · SQLite ' + d.sqlite;
    refreshSchema();
    loadForensics();
    syncServerTriage();
  }}
}}).catch(() => {{
  document.getElementById('mode-badge').textContent = 'Offline · saved data';
}});

hydrateAllViews();
callLiveScorer();
</script>
</body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")

    if site_dir is not None:
        site_dir.mkdir(parents=True, exist_ok=True)
        (site_dir / "index.html").write_text(html, encoding="utf-8")
        (site_dir / ".nojekyll").write_text("", encoding="utf-8")
        if figures_dir and figures_dir.exists():
            dst_img = site_dir / "images"
            dst_img.mkdir(parents=True, exist_ok=True)
            for png in figures_dir.glob("*.png"):
                shutil.copy2(png, dst_img / png.name)
