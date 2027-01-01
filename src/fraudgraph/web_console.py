"""Multi-tab self-contained FraudGraph AI Investigator Web Console generator.

Produces a sleek, zero-CDN, responsive dark-mode web application deployed to
both GitHub Pages (`site/index.html`) and local/FastAPI (`reports/dashboard.html`).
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
    """Emit the full multi-tab interactive Investigator Console and optional Pages bundle."""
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
                "window": str(acc_row["active_window"]),
                "gnn": round(float(a_row.get("graphsage_prob", 0.0)) * 100.0, 1),
                "gbdt": round(float(a_row.get("gbdt_prob", 0.0)) * 100.0, 1),
                "unsup": round(float(a_row.get("unsupervised_score", 0.0)) * 100.0, 1),
                "sql": round(float(a_row.get("sql_typology_score", 0.0)) * 100.0, 1),
                "primary": str(a_row.get("primary_signal", "")),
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

    # Downsample curves slightly so embedded HTML stays crisp & fast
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

    # Include top 200 alerts for fast client-side searching/filtering/CSV download
    alerts_table = []
    for _, row in alerts_df.head(200).iterrows():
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
                "primary": str(row["primary_signal"]),
                "vol": round(float(row["total_volume_usd"]), 2),
                "reasons": json.loads(row["reason_codes_json"]),
            }
        )

    embedded = {
        "nodes": nodes_payload,
        "edges": edges_payload,
        "rings": detected_rings[:20],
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
<title>FraudGraph AI v2.0 — Coordinated Financial Fraud Console</title>
<style>
  :root {{
    --bg: #080f1d; --panel: #0f172a; --panel-2: #162036; --border: #263449;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #f43f5e; --green: #22c55e;
    --amber: #f59e0b; --cyan: #38bdf8; --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}
  header {{ padding: 14px 22px; border-bottom: 1px solid var(--border); background: #0a1222; display: flex; flex-wrap: wrap; gap: 12px; justify-content: space-between; align-items: center; }}
  .brand {{ display: flex; align-items: center; gap: 10px; }}
  .brand-mark {{ width: 32px; height: 32px; border-radius: 9px; background: linear-gradient(135deg, #f43f5e, #a855f7); display: grid; place-items: center; font-weight: 800; font-size: 14px; }}
  .brand h1 {{ margin: 0; font-size: 17px; letter-spacing: 0.2px; }}
  .brand small {{ color: var(--muted); font-size: 11px; display: block; }}
  .header-links {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
  .badge {{ font-size: 11px; padding: 4px 9px; border-radius: 999px; border: 1px solid var(--border); background: var(--panel-2); color: #cbd5e1; text-decoration: none; }}
  .badge.live {{ border-color: rgba(34,197,94,.45); color: #86efac; }}
  nav.tabs {{ display: flex; gap: 6px; padding: 10px 22px 0; border-bottom: 1px solid var(--border); background: #0a1222; overflow-x: auto; }}
  .tab {{ padding: 9px 14px; font-size: 13px; color: var(--muted); cursor: pointer; border: 1px solid transparent; border-bottom: none; border-radius: 9px 9px 0 0; background: transparent; white-space: nowrap; }}
  .tab:hover {{ color: var(--text); background: rgba(30,41,59,.45); }}
  .tab.active {{ color: var(--text); background: var(--bg); border-color: var(--border); font-weight: 600; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; padding: 14px 22px 6px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 13px; }}
  .kpi .lbl {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpi .val {{ font-size: 21px; font-weight: 700; margin-top: 2px; }}
  .kpi .sub {{ font-size: 10.5px; color: var(--muted); margin-top: 1px; }}
  main {{ padding: 12px 22px 26px; }}
  .view {{ display: none; }}
  .view.active {{ display: block; }}
  .grid-graph {{ display: grid; grid-template-columns: 1fr 370px; gap: 12px; min-height: 590px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }}
  .canvas-wrap {{ position: relative; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; min-height: 590px; }}
  canvas#net {{ width: 100%; height: 100%; min-height: 590px; display: block; cursor: grab; }}
  .toolbar {{ position: absolute; top: 10px; left: 10px; right: 10px; display: flex; justify-content: space-between; gap: 6px; flex-wrap: wrap; pointer-events: none; }}
  .toolbar > * {{ pointer-events: auto; }}
  .btn {{ background: rgba(15,23,42,.92); color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 5px 9px; font-size: 11px; cursor: pointer; }}
  .btn:hover {{ border-color: #475569; }}
  .btn.active {{ border-color: var(--accent); background: rgba(244,63,94,.22); }}
  .btn.primary {{ background: #e11d48; border-color: #f43f5e; font-weight: 600; }}
  input, select {{ background: #0a1222; color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 6px 9px; font-size: 12px; }}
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
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 7px 6px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; cursor: pointer; user-select: none; }}
  tr:hover td {{ background: rgba(30,41,59,.45); }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .scorer-grid {{ display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 14px; }}
  .field {{ margin-bottom: 11px; }}
  .field label {{ display: flex; justify-content: space-between; font-size: 12px; color: #cbd5e1; margin-bottom: 4px; }}
  .field input[type=range] {{ width: 100%; accent-color: #f43f5e; }}
  .gauge {{ font-size: 46px; font-weight: 800; letter-spacing: -1px; margin: 4px 0; }}
  pre.sql-box {{ background: #070d19; border: 1px solid var(--border); border-radius: 9px; padding: 12px; overflow-x: auto; font-size: 11.5px; color: #cbd5e1; max-height: 290px; }}
  .curve-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 14px; }}
  canvas.chart {{ width: 100%; height: 270px; background: #0a1222; border: 1px solid var(--border); border-radius: 9px; display: block; }}
  @media (max-width: 980px) {{
    .grid-graph, .two-col, .scorer-grid, .curve-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="brand-mark">FG</div>
    <div>
      <h1>FraudGraph AI v2.0</h1>
      <small>Coordinated Financial Fraud Detection &middot; GraphSAGE-3x GNN &middot; SQL CTE Analytics</small>
    </div>
  </div>
  <div class="header-links">
    <span class="badge live" id="mode-badge">&#9679; Static Bundle Ready</span>
    <a class="badge" href="https://github.com/satnamsinghvohra20-art/FraudGraph-AI" target="_blank" rel="noopener">GitHub Repo</a>
    <button class="btn" onclick="exportAlertsCSV()">Export Alerts CSV</button>
    <button class="btn" onclick="exportSARJSON()">Export SAR JSON</button>
  </div>
</header>

<nav class="tabs">
  <button class="tab active" data-tab="graph">Network Graph Explorer</button>
  <button class="tab" data-tab="scorer">Live Risk Scorer</button>
  <button class="tab" data-tab="benchmarks">Benchmarks &amp; Ablations</button>
  <button class="tab" data-tab="sar">SAR Queue &amp; Alerts</button>
  <button class="tab" data-tab="sql">SQL Analytics Workbench</button>
</nav>

<div class="kpis">
  <div class="kpi"><div class="lbl">Accounts</div><div class="val">{summary['num_accounts']:,}</div><div class="sub">{summary['num_transactions']:,} transactions (30d)</div></div>
  <div class="kpi"><div class="lbl">Hybrid Test PR-AUC</div><div class="val" style="color:var(--accent)">{hybrid_m.get('pr_auc', 0):.3f}</div><div class="sub">Unseen Rings Days 20–29</div></div>
  <div class="kpi"><div class="lbl">Hybrid Test F1</div><div class="val" style="color:var(--green)">{hybrid_m.get('f1', 0):.3f}</div><div class="sub">P@50: {hybrid_m.get('precision_at_50', 0):.2f} &middot; R@50: {hybrid_m.get('recall_at_50', 0):.2f}</div></div>
  <div class="kpi"><div class="lbl">Rings Detected</div><div class="val" style="color:var(--amber)">{ring_m['detected_rings']}/{ring_m['total_rings']}</div><div class="sub">Test: {ring_m['test_detected_rings']}/{ring_m['test_rings']} unseen</div></div>
  <div class="kpi"><div class="lbl">Isolated Clusters</div><div class="val" style="color:var(--cyan)">{summary['detected_candidate_rings']}</div><div class="sub">Fiedler Spectral Bisection</div></div>
  <div class="kpi"><div class="lbl">GraphSAGE-3x PR-AUC</div><div class="val" style="color:var(--purple)">{metrics_payload['models'].get('GraphSAGE-3x GNN (NumPy)', {}).get('pr_auc', 0):.3f}</div><div class="sub">Pure NumPy / SciPy</div></div>
</div>

<main>
  <!-- TAB 1: GRAPH EXPLORER -->
  <section id="view-graph" class="view active">
    <div class="grid-graph">
      <div class="canvas-wrap">
        <div class="toolbar">
          <div style="display:flex;gap:5px;flex-wrap:wrap;" id="filters"></div>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            <input id="node-search" placeholder="Search ACC_00517..." style="width:140px;" />
            <button class="btn" id="toggle-infra" onclick="toggleInfra()">Infra Edges: ON</button>
            <button class="btn" onclick="resetView()">Reset Zoom</button>
          </div>
        </div>
        <canvas id="net"></canvas>
        <div class="tooltip" id="tip"></div>
        <div class="legend" id="legend"></div>
      </div>
      <div class="card" style="max-height:620px;overflow-y:auto;">
        <h2 id="panel-title">Account Inspector</h2>
        <div id="node-detail" style="font-size:12px;color:var(--muted);">Click any node in the graph (or search an account ID) to inspect its GraphSAGE-3x, GBDT, Unsupervised, and SQL signal decomposition plus reason codes. Drag to pan, scroll to zoom.</div>
        <h2 style="margin-top:16px;">Top Isolated Fraud Rings</h2>
        <div style="max-height:260px;overflow-y:auto;">
          <table id="ring-table"><thead><tr><th>Ring</th><th>Size</th><th>Avg</th><th>Volume</th></tr></thead><tbody></tbody></table>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: LIVE RISK SCORER -->
  <section id="view-scorer" class="view">
    <div class="scorer-grid">
      <div class="card">
        <h2>Interactive Transaction Risk Simulator</h2>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:14px;">
          <button class="btn" onclick="applyPreset('normal')">Normal Retail</button>
          <button class="btn" onclick="applyPreset('smurf')">Smurfing Structuring</button>
          <button class="btn" onclick="applyPreset('cycle')">Circular Layering</button>
          <button class="btn" onclick="applyPreset('mule')">Mule Hub Cash-Out</button>
          <button class="btn" onclick="applyPreset('bustout')">Dormant Bust-Out</button>
        </div>
        <div class="two-col">
          <div class="field">
            <label>Amount (USD) <b id="lbl-amt">$8,950</b></label>
            <input type="range" id="sc-amount" min="10" max="20000" step="50" value="8950" oninput="runScore()" />
          </div>
          <div class="field">
            <label>Rail / Transaction Type</label>
            <select id="sc-type" style="width:100%" onchange="runScore()">
              <option value="p2p">P2P</option><option value="wire" selected>Wire</option><option value="ach">ACH</option>
              <option value="card">Card</option><option value="refund">Refund</option><option value="cashout">Cash-Out</option>
            </select>
          </div>
          <div class="field">
            <label>Hour of Day (UTC) <b id="lbl-hour">2</b></label>
            <input type="range" id="sc-hour" min="0" max="23" value="2" oninput="runScore()" />
          </div>
          <div class="field">
            <label>Structuring Count (24h) <b id="lbl-struct">2</b></label>
            <input type="range" id="sc-struct" min="0" max="8" value="2" oninput="runScore()" />
          </div>
          <div class="field">
            <label>Shared Accounts on Device <b id="lbl-shared">4</b></label>
            <input type="range" id="sc-shared" min="1" max="10" value="4" oninput="runScore()" />
          </div>
          <div class="field">
            <label>Pass-Through Ratio <b id="lbl-pt">0.95</b></label>
            <input type="range" id="sc-pt" min="0" max="1.5" step="0.05" value="0.95" oninput="runScore()" />
          </div>
          <div class="field">
            <label>Dormancy Gap (Days) <b id="lbl-dorm">1</b></label>
            <input type="range" id="sc-dorm" min="0" max="30" value="1" oninput="runScore()" />
          </div>
          <div class="field">
            <label>24h Credit Utilization <b id="lbl-util">0.25</b></label>
            <input type="range" id="sc-util" min="0" max="1.5" step="0.05" value="0.25" oninput="runScore()" />
          </div>
          <div class="field">
            <label>Neighbor Avg Risk <b id="lbl-nbr">0.55</b></label>
            <input type="range" id="sc-nbr" min="0" max="1" step="0.05" value="0.55" oninput="runScore()" />
          </div>
          <div class="field">
            <label>Unique In-Senders (24h) <b id="lbl-in">3</b></label>
            <input type="range" id="sc-in" min="0" max="10" value="3" oninput="runScore()" />
          </div>
        </div>
        <div style="display:flex;gap:14px;flex-wrap:wrap;margin-top:8px;font-size:12px;">
          <label><input type="checkbox" id="sc-intl" checked onchange="runScore()" /> International</label>
          <label><input type="checkbox" id="sc-emu" checked onchange="runScore()" /> Emulator Device</label>
          <label><input type="checkbox" id="sc-cyc" onchange="runScore()" /> In Directed Cycle</label>
        </div>
      </div>

      <div class="card">
        <h2>Real-Time Risk Assessment</h2>
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <div>
            <div class="gauge" id="sc-gauge">0.0</div>
            <div style="font-size:12px;color:var(--muted);">Composite Risk Score (0–100)</div>
          </div>
          <div style="text-align:right;">
            <span class="pill" id="sc-tier" style="font-size:13px;padding:5px 12px;">LOW</span>
            <div style="font-size:12px;margin-top:6px;">Action: <b id="sc-action">AUTO_APPROVE</b></div>
            <div style="font-size:10.5px;color:var(--muted);margin-top:3px;" id="sc-source">Client engine (synced with /api/v1/score)</div>
          </div>
        </div>
        <div id="sc-bars" style="margin-top:14px;"></div>
        <h3>Triggered Reason Codes</h3>
        <div id="sc-reasons"></div>
        <h3>API Equivalent</h3>
        <pre class="sql-box" id="sc-curl" style="max-height:150px;"></pre>
      </div>
    </div>
  </section>

  <!-- TAB 3: BENCHMARKS & ABLATIONS -->
  <section id="view-benchmarks" class="view">
    <div class="curve-grid">
      <div class="card"><h2>ROC Curves (Unseen Test Rings)</h2><canvas id="roc-canvas" class="chart"></canvas></div>
      <div class="card"><h2>Precision-Recall Curves (Imbalanced Test)</h2><canvas id="pr-canvas" class="chart"></canvas></div>
    </div>
    <div class="card" style="margin-bottom:14px;overflow-x:auto;">
      <h2>Model Benchmark (95% Stratified Bootstrap Confidence Intervals)</h2>
      <table id="bench-table">
        <thead><tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>PR 95% CI</th><th>F1</th><th>Precision</th><th>Recall</th><th>P@50</th><th>R@50</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="two-col">
      <div class="card">
        <h2>Feature-Set Ablation Study (PR-AUC)</h2>
        <div id="ablation-bars"></div>
      </div>
      <div class="card">
        <h2>Top Permutation Signals</h2>
        <div id="feat-bars"></div>
      </div>
    </div>
  </section>

  <!-- TAB 4: SAR QUEUE & ALERTS -->
  <section id="view-sar" class="view">
    <div class="card" style="margin-bottom:14px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <h2 style="margin:0;border:none;padding:0;">Investigator Alert Queue (Top 200)</h2>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <input id="alert-search" placeholder="Filter account or reason..." oninput="renderAlerts()" />
          <select id="alert-tier" onchange="renderAlerts()">
            <option value="">All Tiers</option>
            <option value="CRITICAL">CRITICAL</option>
            <option value="HIGH">HIGH</option>
            <option value="MEDIUM">MEDIUM</option>
            <option value="LOW">LOW</option>
          </select>
        </div>
      </div>
      <div style="max-height:360px;overflow-y:auto;">
        <table id="alerts-table">
          <thead><tr><th>Account</th><th>Ring</th><th>Risk</th><th>Tier</th><th>GNN</th><th>GBDT</th><th>Unsup</th><th>SQL</th><th>Volume</th><th>Reasons</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h2>Detected Ring SAR Case Packets</h2>
      <div id="sar-cards" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:10px;"></div>
    </div>
  </section>

  <!-- TAB 5: SQL WORKBENCH -->
  <section id="view-sql" class="view">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <h2 style="margin:0;border:none;padding:0;">Analytical SQL Typology Queries (`sql/typologies.sql`)</h2>
        <select id="sql-select" onchange="renderSQL()" style="min-width:260px;"></select>
      </div>
      <div style="font-size:12px;color:var(--muted);margin-bottom:8px;" id="sql-meta"></div>
      <pre class="sql-box" id="sql-code"></pre>
      <h3 style="margin-top:14px;">Precomputed Query Results</h3>
      <div style="overflow-x:auto;max-height:320px;">
        <table id="sql-results"><thead></thead><tbody></tbody></table>
      </div>
    </div>
  </section>
</main>

<script>
const DATA = {data_json};
const CURVE_COLORS = {{
  'SQL Rules Only': '#94a3b8',
  'Tabular LogReg (SQL)': '#64748b',
  'Tabular GBDT (SQL)': '#38bdf8',
  'Unsupervised Graph Anomaly': '#a855f7',
  'Graph GBDT (SQL+Graph)': '#f59e0b',
  'GraphSAGE-3x GNN (NumPy)': '#22c55e',
  'GraphSAGE+Diff (NumPy)': '#10b981',
  'FraudGraph Hybrid Ensemble': '#f43f5e'
}};

// Tab switching
document.querySelectorAll('.tab').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('view-' + btn.dataset.tab).classList.add('active');
    if (btn.dataset.tab === 'graph') resizeGraph();
    if (btn.dataset.tab === 'benchmarks') drawCurves();
  }};
}});

// --- GRAPH EXPLORER ---
const canvas = document.getElementById('net');
const ctx = canvas.getContext('2d');
const tip = document.getElementById('tip');
let activeTypology = 'all', highlightRing = '', selectedIdx = null, showInfra = true;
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
function toggleInfra() {{
  showInfra = !showInfra;
  document.getElementById('toggle-infra').textContent = 'Infra Edges: ' + (showInfra ? 'ON' : 'OFF');
  drawGraph();
}}
function resetView() {{ scale = 1.0; panX = 0; panY = 0; highlightRing = ''; drawGraph(); }}

function drawGraph() {{
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w) return;
  ctx.clearRect(0, 0, w, h);
  DATA.edges.forEach(e => {{
    if (e.k === 'infra' && !showInfra) return;
    const a = DATA.nodes[e.s], b = DATA.nodes[e.t];
    if (activeTypology !== 'all' && a.typology !== activeTypology && b.typology !== activeTypology) return;
    const [x1, y1] = worldToScreen(a.x, a.y);
    const [x2, y2] = worldToScreen(b.x, b.y);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
    if (e.k === 'infra') {{
      ctx.setLineDash([4, 4]); ctx.strokeStyle = 'rgba(192,132,252,0.45)'; ctx.lineWidth = 1.1;
    }} else {{
      ctx.setLineDash([]); ctx.strokeStyle = 'rgba(100,116,139,0.28)'; ctx.lineWidth = 0.85;
    }}
    ctx.stroke();
  }});
  ctx.setLineDash([]);
  DATA.nodes.forEach((n, idx) => {{
    const show = activeTypology === 'all' || n.typology === activeTypology;
    const inRing = !highlightRing || n.ring === highlightRing;
    const [x, y] = worldToScreen(n.x, n.y);
    const rad = Math.max(4, Math.min(13, 4 + n.risk * 0.085));
    ctx.globalAlpha = show ? (inRing ? 0.96 : 0.14) : 0.08;
    ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2);
    ctx.fillStyle = DATA.colors[n.typology] || '#64748b'; ctx.fill();
    if (idx === selectedIdx || (highlightRing && n.ring === highlightRing)) {{
      ctx.strokeStyle = '#f8fafc'; ctx.lineWidth = 2.0; ctx.stroke();
    }}
  }});
  ctx.globalAlpha = 1;
}}

function barHTML(lbl, val, col) {{
  return `<div class="bar-row"><div style="display:flex;justify-content:space-between"><span>${{lbl}}</span><b>${{val.toFixed(1)}}%</b></div><div class="bar-bg"><div class="bar-fill" style="width:${{Math.min(100,val)}}%;background:${{col}}"></div></div></div>`;
}}

function inspectNode(idx) {{
  selectedIdx = idx;
  const n = DATA.nodes[idx];
  document.getElementById('panel-title').textContent = n.id + ' (' + n.risk + '/100)';
  const pills = (n.reasons || []).map(r => `<span class="pill">${{r}}</span>`).join('') || '<span class="pill">NO_FLAGS</span>';
  document.getElementById('node-detail').innerHTML =
    `<div style="margin-bottom:8px;color:#e2e8f0"><span class="pill tier-${{n.tier}}">${{n.tier}}</span> Typology: <b>${{n.typology}}</b><br/>Type: <b>${{n.account_type}}</b> &middot; Ring: <b>${{n.ring || 'N/A'}}</b> &middot; Vol: <b>$${{n.vol.toLocaleString()}}</b></div>`
    + barHTML('GraphSAGE-3x GNN', n.gnn, '#22c55e')
    + barHTML('Graph GBDT', n.gbdt, '#f59e0b')
    + barHTML('Unsupervised Graph Anomaly', n.unsup, '#a855f7')
    + barHTML('SQL Typology Score', n.sql, '#38bdf8')
    + `<div style="margin-top:8px"><div style="font-size:11px;color:#94a3b8;margin-bottom:4px">Reason Codes</div>${{pills}}</div>`;
  drawGraph();
}}

canvas.addEventListener('mousedown', e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
canvas.addEventListener('mousemove', e => {{
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  if (dragging) {{
    panX += e.clientX - lastX; panY += e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY; drawGraph(); return;
  }}
  let hit = null, bestD = 14;
  DATA.nodes.forEach((n, idx) => {{
    const [x, y] = worldToScreen(n.x, n.y);
    const d = Math.hypot(mx - x, my - y);
    if (d < bestD) {{ bestD = d; hit = n; }}
  }});
  if (hit) {{
    tip.style.display = 'block'; tip.style.left = (mx + 14) + 'px'; tip.style.top = (my + 12) + 'px';
    tip.innerHTML = `<b>${{hit.id}}</b> &middot; ${{hit.risk}}/100<br/>${{hit.typology}} (${{hit.tier}})<br/>Ring: ${{hit.ring || 'N/A'}}`;
  }} else tip.style.display = 'none';
}});
canvas.addEventListener('wheel', e => {{ e.preventDefault(); scale = Math.max(0.45, Math.min(4.2, scale * (e.deltaY < 0 ? 1.12 : 0.89))); drawGraph(); }});
canvas.addEventListener('click', e => {{
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let best = null, bestD = 16;
  DATA.nodes.forEach((n, idx) => {{
    const [x, y] = worldToScreen(n.x, n.y);
    const d = Math.hypot(mx - x, my - y);
    if (d < bestD) {{ bestD = d; best = idx; }}
  }});
  if (best !== null) inspectNode(best);
}});
document.getElementById('node-search').addEventListener('keydown', e => {{
  if (e.key !== 'Enter') return;
  const q = e.target.value.trim().toUpperCase();
  const idx = DATA.nodes.findIndex(n => n.id.includes(q));
  if (idx >= 0) {{ highlightRing = DATA.nodes[idx].ring; inspectNode(idx); }}
}});

const filterBox = document.getElementById('filters');
['all', 'circular_layering', 'mule_funnel', 'shared_infra_cluster', 'collusive_merchant', 'bust_out_syndicate'].forEach(t => {{
  const b = document.createElement('button');
  b.className = 'btn' + (t === 'all' ? ' active' : '');
  b.textContent = t === 'all' ? 'All' : t.replace(/_/g, ' ');
  b.onclick = () => {{
    activeTypology = t; highlightRing = '';
    filterBox.querySelectorAll('.btn').forEach(x => x.classList.remove('active'));
    b.classList.add('active'); drawGraph();
  }};
  filterBox.appendChild(b);
}});
const leg = document.getElementById('legend');
Object.entries(DATA.colors).forEach(([k, c]) => {{
  leg.innerHTML += `<span><i class="dot" style="background:${{c}}"></i>${{k.replace(/_/g,' ')}}</span>`;
}});
const rBody = document.querySelector('#ring-table tbody');
DATA.rings.forEach(r => {{
  const tr = document.createElement('tr');
  tr.innerHTML = `<td><b>${{r.detected_ring_id}}</b></td><td>${{r.size}}</td><td>${{r.avg_risk_score}}</td><td>$${{Math.round(r.internal_volume_usd).toLocaleString()}}</td>`;
  tr.onclick = () => {{ highlightRing = (highlightRing === r.detected_ring_id ? '' : r.detected_ring_id); drawGraph(); }};
  rBody.appendChild(tr);
}});

// --- LIVE RISK SCORER ---
function sigmoid(z) {{ return 1 / (1 + Math.exp(-Math.max(Math.min(z, 30), -30))); }}
function applyPreset(p) {{
  const map = {{
    normal:  [85, 'card', 14, 0, 1, 0.05, 1, 0.12, 0.04, 0, false, false, false],
    smurf:   [9450, 'ach', 23, 4, 2, 0.70, 2, 0.45, 0.65, 5, false, false, false],
    cycle:   [8200, 'wire', 2, 1, 2, 0.95, 1, 0.40, 0.78, 2, true, false, true],
    mule:    [9100, 'cashout', 1, 3, 2, 0.98, 1, 0.55, 0.72, 7, true, false, false],
    bustout: [6400, 'cashout', 3, 0, 5, 0.85, 18, 0.95, 0.82, 1, true, true, false]
  }}[p];
  ['sc-amount','sc-type','sc-hour','sc-struct','sc-shared','sc-pt','sc-dorm','sc-util','sc-nbr','sc-in'].forEach((id, i) => document.getElementById(id).value = map[i]);
  document.getElementById('sc-intl').checked = map[10];
  document.getElementById('sc-emu').checked = map[11];
  document.getElementById('sc-cyc').checked = map[12];
  runScore();
}}

function runScore() {{
  const amt = +document.getElementById('sc-amount').value;
  const txType = document.getElementById('sc-type').value;
  const hour = +document.getElementById('sc-hour').value;
  const structCnt = +document.getElementById('sc-struct').value;
  const shared = +document.getElementById('sc-shared').value;
  const pt = +document.getElementById('sc-pt').value;
  const dorm = +document.getElementById('sc-dorm').value;
  const util = +document.getElementById('sc-util').value;
  const nbr = +document.getElementById('sc-nbr').value;
  const inCnt = +document.getElementById('sc-in').value;
  const intl = document.getElementById('sc-intl').checked;
  const emu = document.getElementById('sc-emu').checked;
  const cyc = document.getElementById('sc-cyc').checked;

  document.getElementById('lbl-amt').textContent = '$' + amt.toLocaleString();
  document.getElementById('lbl-hour').textContent = hour;
  document.getElementById('lbl-struct').textContent = structCnt;
  document.getElementById('lbl-shared').textContent = shared;
  document.getElementById('lbl-pt').textContent = pt.toFixed(2);
  document.getElementById('lbl-dorm').textContent = dorm;
  document.getElementById('lbl-util').textContent = util.toFixed(2);
  document.getElementById('lbl-nbr').textContent = nbr.toFixed(2);
  document.getElementById('lbl-in').textContent = inCnt;

  const isNight = hour >= 22 || hour <= 5;
  const isStructAmt = amt >= 7500 && amt < 10000;
  const isHighRail = ['cashout','wire','refund'].includes(txType);

  let sqlR = (isStructAmt ? 0.34 : 0) + (structCnt >= 2 ? Math.min(0.45, 0.16 * structCnt) : 0)
    + (util >= 0.7 && dorm >= 6 ? 0.55 : 0) + (isNight && intl ? 0.25 : (isNight || intl ? 0.10 : 0))
    + (isHighRail && amt >= 2000 ? 0.10 : 0);
  const sqlS = Math.min(1, sqlR);
  let grR = (cyc ? 0.56 : 0) + (emu && shared >= 3 ? 0.52 : (shared >= 4 ? 0.22 : 0))
    + (inCnt >= 4 && pt >= 0.7 && pt <= 1.25 ? 0.48 : (pt >= 0.85 && txType === 'cashout' ? 0.28 : 0));
  const grS = Math.min(1, grR);
  const gnnS = sigmoid(-2.75 + 2.85 * nbr + 2.15 * grS + 1.85 * sqlS + (cyc ? 0.75 : 0) + (emu && shared >= 3 ? 0.65 : 0));
  const unS = Math.min(1, 0.10 + (isNight ? 0.26 : 0) + 0.22 * Math.min(util / 1.2, 1) + 0.22 * Math.min(shared / 6, 1) + 0.20 * Math.min(amt / 12000, 1) * (isHighRail ? 1 : 0.4));
  const risk = Math.min(100, Math.max(0, (0.38 * gnnS + 0.28 * grS + 0.20 * sqlS + 0.14 * unS) * 100));

  let tier = 'LOW', action = 'AUTO_APPROVE', color = '#94a3b8';
  if (risk >= 80) {{ tier = 'CRITICAL'; action = 'BLOCK_AND_FILE_SAR'; color = '#f43f5e'; }}
  else if (risk >= 62) {{ tier = 'HIGH'; action = 'MANUAL_REVIEW'; color = '#f59e0b'; }}
  else if (risk >= 42) {{ tier = 'MEDIUM'; action = 'STEP_UP_MFA'; color = '#38bdf8'; }}

  const reasons = [];
  if (cyc) reasons.push('CIRCULAR_CYCLE_DETECTED');
  if (isStructAmt || structCnt >= 2) reasons.push('STRUCTURING_BELOW_THRESHOLD');
  if (inCnt >= 4 && pt >= 0.7 && pt <= 1.25) reasons.push('RAPID_PASS_THROUGH_MULE');
  if (emu && shared >= 3) reasons.push('SHARED_EMULATOR_CLUSTER');
  if (util >= 0.7 && dorm >= 6) reasons.push('DORMANT_BUST_OUT_SPIKE');
  if (nbr >= 0.5) reasons.push('HIGH_GNN_RISK_NEIGHBORHOOD');
  if (isNight && intl) reasons.push('NIGHT_INTL_VELOCITY');
  if (!reasons.length) reasons.push('NORMAL_TRANSACTION_PROFILE');

  const gauge = document.getElementById('sc-gauge');
  gauge.textContent = risk.toFixed(1); gauge.style.color = color;
  const tBadge = document.getElementById('sc-tier');
  tBadge.textContent = tier; tBadge.className = 'pill tier-' + tier;
  document.getElementById('sc-action').textContent = action;
  document.getElementById('sc-bars').innerHTML =
    barHTML('GNN Message Passing', gnnS * 100, '#22c55e')
    + barHTML('Graph Topology / Infra', grS * 100, '#f59e0b')
    + barHTML('SQL Behavioral Rules', sqlS * 100, '#38bdf8')
    + barHTML('Unsupervised Anomaly', unS * 100, '#a855f7');
  document.getElementById('sc-reasons').innerHTML = reasons.map(r => `<span class="pill">${{r}}</span>`).join('');
  const payload = {{ amount: amt, tx_type: txType, hour_of_day: hour, is_international: intl, structuring_24h_count: structCnt, device_is_emulator: emu, device_shared_accounts: shared, in_directed_cycle: cyc, pass_through_ratio: pt, dormancy_days_before_tx: dorm, credit_utilization_24h: util, neighbor_avg_risk: nbr, unique_in_senders_24h: inCnt }};
  document.getElementById('sc-curl').textContent = 'curl -X POST /api/v1/score -H "Content-Type: application/json" -d \\'' + JSON.stringify(payload) + '\\'';
}}

// --- BENCHMARKS & CURVES ---
function drawLinePlot(canvasId, xKey, yKey, xLbl, yLbl, diag) {{
  const cv = document.getElementById(canvasId);
  if (!cv || !cv.clientWidth) return;
  const c = cv.getContext('2d');
  cv.width = cv.clientWidth * window.devicePixelRatio;
  cv.height = 270 * window.devicePixelRatio;
  c.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
  const w = cv.clientWidth, h = 270, pad = 38;
  c.clearRect(0, 0, w, h);
  c.strokeStyle = '#1e293b'; c.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {{
    const gx = pad + (w - pad - 16) * i / 4;
    const gy = 16 + (h - pad - 16) * i / 4;
    c.beginPath(); c.moveTo(gx, 16); c.lineTo(gx, h - pad); c.stroke();
    c.beginPath(); c.moveTo(pad, gy); c.lineTo(w - 16, gy); c.stroke();
  }}
  if (diag) {{
    c.setLineDash([4,4]); c.strokeStyle = '#475569';
    c.beginPath(); c.moveTo(pad, h - pad); c.lineTo(w - 16, 16); c.stroke(); c.setLineDash([]);
  }}
  Object.entries(DATA.curves).forEach(([name, cd]) => {{
    c.beginPath();
    c.strokeStyle = CURVE_COLORS[name] || '#cbd5e1';
    c.lineWidth = name.includes('Hybrid') ? 2.6 : 1.5;
    cd[xKey].forEach((xv, i) => {{
      const px = pad + xv * (w - pad - 16);
      const py = (h - pad) - cd[yKey][i] * (h - pad - 16);
      if (i === 0) c.moveTo(px, py); else c.lineTo(px, py);
    }});
    c.stroke();
  }});
  c.fillStyle = '#94a3b8'; c.font = '11px system-ui';
  c.fillText(xLbl, w / 2 - 20, h - 10);
  c.fillText(yLbl, 6, 14);
}}
function drawCurves() {{
  drawLinePlot('roc-canvas', 'fpr', 'tpr', 'False Positive Rate', 'TPR', true);
  drawLinePlot('pr-canvas', 'recall', 'precision', 'Recall', 'Prec', false);
}}

const bBody = document.querySelector('#bench-table tbody');
Object.entries(DATA.models).forEach(([name, m]) => {{
  const ci = m.pr_auc_ci95 ? `[${{m.pr_auc_ci95[0].toFixed(3)}}, ${{m.pr_auc_ci95[1].toFixed(3)}}]` : '-';
  bBody.innerHTML += `<tr><td><b>${{name}}</b></td><td>${{m.roc_auc.toFixed(4)}}</td><td style="color:#fda4af"><b>${{m.pr_auc.toFixed(4)}}</b></td><td style="color:#94a3b8">${{ci}}</td><td><b>${{m.f1.toFixed(4)}}</b></td><td>${{m.precision.toFixed(4)}}</td><td>${{m.recall.toFixed(4)}}</td><td>${{(m.precision_at_50||0).toFixed(4)}}</td><td>${{(m.recall_at_50||0).toFixed(4)}}</td></tr>`;
}});
document.getElementById('ablation-bars').innerHTML = (DATA.ablation || []).map(a =>
  barHTML(`${{a.stage}} (${{a.features}} feats)`, a.pr_auc * 100, '#38bdf8')
).join('');
const maxImp = Math.max(...DATA.features.map(f => f.importance), 0.001);
document.getElementById('feat-bars').innerHTML = DATA.features.slice(0, 10).map(f =>
  `<div class="bar-row"><div style="display:flex;justify-content:space-between"><span>${{f.feature}}</span><b>${{f.importance.toFixed(4)}}</b></div><div class="bar-bg"><div class="bar-fill" style="width:${{(f.importance/maxImp)*100}}%;background:${{f.feature.startsWith('graph_')?'#f59e0b':f.feature.startsWith('sql_')?'#22c55e':'#38bdf8'}}"></div></div></div>`
).join('');

// --- SAR & ALERTS ---
function renderAlerts() {{
  const q = (document.getElementById('alert-search').value || '').trim().toLowerCase();
  const tier = document.getElementById('alert-tier').value;
  const rows = DATA.alerts.filter(a => (!tier || a.tier === tier) && (!q || a.account_id.toLowerCase().includes(q) || a.ring.toLowerCase().includes(q) || a.reasons.join(' ').toLowerCase().includes(q)));
  document.querySelector('#alerts-table tbody').innerHTML = rows.slice(0, 100).map(a =>
    `<tr><td><b>${{a.account_id}}</b></td><td>${{a.ring || '-'}}</td><td><b>${{a.risk.toFixed(1)}}</b></td><td><span class="pill tier-${{a.tier}}">${{a.tier}}</span></td><td>${{a.gnn}}%</td><td>${{a.gbdt}}%</td><td>${{a.unsup}}%</td><td>${{a.sql}}%</td><td>$${{Math.round(a.vol).toLocaleString()}}</td><td>${{a.reasons.slice(0,2).map(r=>`<span class="pill">${{r}}</span>`).join('')}}</td></tr>`
  ).join('');
}}
document.getElementById('sar-cards').innerHTML = DATA.rings.slice(0, 12).map(r =>
  `<div class="card" style="background:var(--panel-2)"><div style="display:flex;justify-content:space-between"><b>${{r.detected_ring_id}}</b><span class="pill tier-CRITICAL">Max ${{r.max_risk_score}}</span></div><div style="font-size:12px;color:var(--muted);margin:5px 0">${{r.size}} accounts &middot; ${{r.internal_tx_edges}} tx edges &middot; ${{r.internal_infra_edges}} infra links &middot; $${{Math.round(r.internal_volume_usd).toLocaleString()}}</div><div style="font-size:11px">Density: <b>${{r.density}}</b> &middot; Top: <b>${{r.member_accounts.slice(0,3).join(', ')}}</b></div></div>`
).join('');

// --- SQL WORKBENCH ---
const sqlSel = document.getElementById('sql-select');
DATA.sql_workbench.forEach((q, idx) => {{
  const opt = document.createElement('option'); opt.value = idx; opt.textContent = `${{q.name}} (${{q.total_rows}} rows)`;
  sqlSel.appendChild(opt);
}});
function renderSQL() {{
  const q = DATA.sql_workbench[+sqlSel.value || 0];
  if (!q) return;
  document.getElementById('sql-meta').textContent = `Showing top ${{q.rows.length}} of ${{q.total_rows}} matched rows executed on SQLite warehouse.`;
  document.getElementById('sql-code').textContent = q.sql;
  const thead = document.querySelector('#sql-results thead');
  const tbody = document.querySelector('#sql-results tbody');
  if (!q.rows.length) {{ thead.innerHTML = ''; tbody.innerHTML = '<tr><td>No rows</td></tr>'; return; }}
  const cols = Object.keys(q.rows[0]);
  thead.innerHTML = '<tr>' + cols.map(c => `<th>${{c}}</th>`).join('') + '</tr>';
  tbody.innerHTML = q.rows.map(r => '<tr>' + cols.map(c => `<td>${{r[c] === null ? '' : String(r[c])}}</td>`).join('') + '</tr>').join('');
}}

// --- EXPORTS ---
function download(name, text, mime) {{
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {{ type: mime }}));
  a.download = name; a.click(); URL.revokeObjectURL(a.href);
}}
function exportAlertsCSV() {{
  const hdr = 'account_id,ring,risk_score,risk_tier,gnn_pct,gbdt_pct,unsup_pct,sql_pct,volume_usd,reasons';
  const lines = DATA.alerts.map(a => [a.account_id, a.ring, a.risk, a.tier, a.gnn, a.gbdt, a.unsup, a.sql, a.vol, '"' + a.reasons.join('|') + '"'].join(','));
  download('fraudgraph_alerts.csv', [hdr, ...lines].join('\\n'), 'text/csv');
}}
function exportSARJSON() {{
  download('fraudgraph_sar_packets.json', JSON.stringify(DATA.rings, null, 2), 'application/json');
}}

// Detect if hosted behind FastAPI backend
if (location.protocol.startsWith('http')) {{
  fetch('/health').then(r => r.ok ? r.json() : null).then(d => {{
    if (d && d.status === 'ok') {{
      document.getElementById('mode-badge').textContent = '● Live FastAPI v' + (d.version || '2.0');
    }}
  }}).catch(() => {{}});
}}

resizeGraph();
runScore();
renderAlerts();
renderSQL();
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
