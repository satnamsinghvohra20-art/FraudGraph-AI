# FraudGraph AI

## Transaction workspace

The FastAPI routes `/` and `/dashboard` start empty. Use a local CSV or a read-only Razorpay snapshot. The previous seeded console stays separate at `/demo`. Legacy analysis, SQL, triage and report routes belong to that sandbox. Never submit sensitive information to those routes. GitHub Pages hosts a static demo only.

### Razorpay setup

In the Vercel project environment settings, configure each environment you need. Keep live credentials scoped to Production. Redeploy after changing variables.

| Mode | Server key ID | Server key secret | Separate private workspace token |
| --- | --- | --- | --- |
| Test | RAZORPAY_TEST_KEY_ID | RAZORPAY_TEST_KEY_SECRET | FRAUDGRAPH_TEST_TOKEN |
| Live | RAZORPAY_LIVE_KEY_ID | RAZORPAY_LIVE_KEY_SECRET | FRAUDGRAPH_LIVE_TOKEN |

Use matching [Razorpay API keys](https://razorpay.com/docs/api/authentication/) with the rzp_test_ or rzp_live_ prefix. Generate a different access token for each mode locally with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Use only the corresponding workspace token in the browser. Never commit keys or enter provider secrets in the website. Anyone with that token can read the mode's payments. Rotate it to revoke access. This single-merchant workspace has no per-user permissions or persistent audit history.

Select the environment and time window, then fetch payments. The server uses [GET /v1/payments](https://razorpay.com/docs/api/payments/fetch-all-payments/) with a fixed window and pages of 100, rejecting partial snapshots above 1,000 payments. All methods and statuses are retained for INR. Totals include gross captured and refunded payments less recorded refunds for net. They do not represent bank settlements. Method and status filters affect the table only. Payer aliases are local to each response and may refer to a customer, UPI address or card, not a verified person. Refresh a snapshot by re-entering its access token. Decisions carry forward for records still in the window with unchanged amount, status and refunds. Export decisions before refreshing or clearing the session. No automatic polling, webhooks or financial write operations are enabled.

CSV review accepts a single currency and runs locally in memory. Add more rows for the same ledger with distinct transaction references. Server outlier scoring is optional and uses only relative numerical features. Scores are batch-specific. Review exports contain sensitive identifiers. Keep them private. Verify with test mode before using live records. The public demo and bearer-token reader are not an enterprise compliance or fraud prevention system.

## Advanced demo and research pipeline

> **Real-time coordinated financial fraud detection platform — upload any real transaction CSV (PaySim, bank wires, UPI/P2P, card logs), run Benford forensics & PSI drift checks, query a live SQLite warehouse, execute sparse graph algorithms + GraphSAGE-3x GNN, and triage fraud rings in production.**

[![Live App](https://img.shields.io/badge/Live%20App-Vercel%20FastAPI-000000?logo=vercel&logoColor=white)](https://fraudgraph-ai-liard.vercel.app)
[![CI](https://github.com/satnamsinghvohra20-art/FraudGraph-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/satnamsinghvohra20-art/FraudGraph-AI/actions/workflows/ci.yml)
[![Deploy Pages](https://github.com/satnamsinghvohra20-art/FraudGraph-AI/actions/workflows/pages.yml/badge.svg)](https://github.com/satnamsinghvohra20-art/FraudGraph-AI/actions/workflows/pages.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-SQLite%20CTEs%20%26%20Window%20Functions-003B57?logo=sqlite&logoColor=white)
![Graph ML](https://img.shields.io/badge/Graph%20ML-GraphSAGE--3x%20%2B%20Risk%20Diffusion-f43f5e)
![Docker](https://img.shields.io/badge/Deploy-Vercel%20%7C%20Docker%20%7C%20Render-2496ED)
![License](https://img.shields.io/badge/License-MIT-22c55e)

**Live Full-Stack Production App (Vercel Python FastAPI + SQLite):** https://fraudgraph-ai-liard.vercel.app *(Swagger API docs at `/docs`; auto-deploys from `main` via [`app.py`](app.py) + [`vercel.json`](vercel.json))*

### What's Real in v3.2
- **Upload & Analyze ANY Real Transaction CSV (`POST /api/v1/analyze`):** Auto-maps **PaySim** (`nameOrig`, `nameDest`, `amount`, `step`, `type`, `isFraud`) and standard banking/fintech CSVs up to 4.2 MB / 15,000 rows (with RFC-4180 quote-aware header parsing). Runs real SQLite ingestion, SQL CTE/window feature engineering, all 6 SQL typology queries, sparse graph analytics, unsupervised anomaly detection (no labels needed), **and** live `GraphSAGE-2x + GBDT` training when ground-truth fraud labels are present.
- **Forensics, Cycles & Drift (`GET /api/v1/forensics`, `GET /api/v1/drift`):** Live **Benford's Law first-digit test** (MAD conformity & Chi-square), **daily volume/high-risk timeline**, **structuring-threshold histogram**, **clickable directed round-trip cycles** that jump straight into the Network Graph to isolate the exact loop, and **Population Stability Index (PSI)** drift monitoring.
- **Live Read-Only SQL Console (`POST /api/v1/sql`, `POST /api/v1/sql/explain`, `GET /api/v1/schema`):** Execute custom `SELECT` / `WITH` CTE queries (`Ctrl+Enter`) and inspect SQLite covering-index query plans (`PRAGMA query_only = ON`; DDL/write keywords, comment-bypass attempts, and multi-statement queries blocked with HTTP `400`).
- **Single & Batch Real-Time Scoring (`POST /api/v1/score`, `POST /api/v1/score/batch`):** Score 1 to 500 events per request with live round-trip latency, signal decomposition, reason codes, and recommended action.
- **Hardening, Triage & Exports (`POST/GET /api/v1/triage`):** Request-ID & process-time observability middleware, security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`), DOM XSS escaping (`esc()`), CSV formula-injection neutralization (`csvSafe()`), printable SAR case reports, and analyst triage decisions persisted in SQLite.

FraudGraph AI v2.0 is an end-to-end, reproducible anti-money-laundering (AML) and coordinated fraud-ring detection platform combining **Python**, **Graph ML**, and **SQL**. It constructs a multi-layer financial network (transfers, shared emulator/device infrastructure, and collusive merchant refunds), executes point-in-time SQL feature engineering and recursive-CTE typology detection, trains a **3-seed bagged inductive GraphSAGE-3x GNN + risk diffusion** alongside **Gradient Boosting** and **Unsupervised Graph Anomaly Detection**, serves real-time scoring over **FastAPI**, and ships a **5-tab interactive Investigator Web Console**.

---

## Key Results (Unseen Temporal Test Rings)

Evaluated strictly on **1,526 accounts** (`1,465` normal + **`61` unseen fraud accounts** across **10 brand-new fraud rings** activating in Days 20–29). Supervised models train solely on observable transactions and device links from **Days 0–19** (`74` fraud accounts).

| Model | ROC-AUC | PR-AUC | PR-AUC 95% CI | F1 @ 0.50 | Precision | Recall | P@50 | R@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SQL Rules Only | 0.8822 | 0.6231 | `[0.495, 0.730]` | 0.4966 | 0.4286 | 0.5902 | 0.7000 | 0.5738 |
| Unsupervised Graph Anomaly (IF + LOF + MAD) | 0.9722 | 0.7639 | `[0.667, 0.854]` | 0.4953 | 0.3464 | 0.8689 | 0.7400 | 0.6066 |
| Tabular Logistic Regression (SQL only) | 0.9962 | 0.9176 | `[0.869, 0.959]` | 0.8092 | 0.7571 | 0.8689 | 0.9000 | 0.7377 |
| Tabular GBDT (SQL only) | 0.9919 | 0.9200 | `[0.861, 0.960]` | 0.8421 | 0.9057 | 0.7869 | 0.9400 | 0.7705 |
| Graph GBDT (SQL + Graph + PPMI Embeddings) | 0.9984 | 0.9664 | `[0.936, 0.987]` | 0.8943 | 0.8871 | 0.9016 | 0.9400 | 0.7705 |
| GraphSAGE-3x GNN (3-Seed Pure NumPy/SciPy) | 0.9992 | 0.9823 | `[0.963, 0.996]` | 0.9138 | 0.9636 | 0.8689 | 0.9800 | 0.8033 |
| GraphSAGE-3x + Risk Diffusion | **0.9994** | 0.9864 | `[0.970, 0.997]` | 0.9027 | **0.9808** | 0.8361 | 0.9800 | 0.8033 |
| **FraudGraph Hybrid Ensemble** | **0.9994** | **0.9873** | **`[0.971, 0.998]`** | **0.9244** | 0.9483 | **0.9016** | **1.0000** | **0.8197** |

### Feature-Set Ablation Study (Unseen Test Set)

| Stage | Features | PR-AUC | ROC-AUC | Gain vs SQL-Only |
| :--- | :---: | :---: | :---: | :---: |
| SQL Window Features Only | 50 | 0.9200 | 0.9919 | baseline |
| + SQL Typology Flags | 57 | 0.9456 | 0.9926 | `+0.0256` |
| + Graph Topology & Cycles | 89 | 0.9695 | 0.9986 | `+0.0495` |
| + PPMI Spectral Embeddings | 105 | 0.9664 | 0.9984 | `+0.0464` |
| **+ GraphSAGE-3x + Diffusion Ensemble** | **105** | **0.9873** | **0.9994** | **`+0.0673`** |

- **Overall Ring Discovery Rate:** **22 / 22 (100.0%)** ground-truth fraud rings surfaced (`19` cohesive candidate rings isolated via strong-edge components + Fiedler spectral bisection)
- **Unseen Test Ring Detection Rate:** **10 / 10 (100.0%)** future rings activating after Day 20 detected
- **Normal Account False Positive Rate:** **0.34%** (`5 / 1,465` normal accounts above MEDIUM threshold `42/100`, down from `0.55%` in v1.0)
- **GraphSAGE-3x Loss:** `1.0634 → 0.1009` (label-smoothed, L2-regularized analytical backpropagation verified against central finite-difference gradients in [`tests/test_graph_and_gnn.py`](tests/test_graph_and_gnn.py))

![Model Comparison on Unseen Temporal Test Rings](docs/images/model_comparison.png)

---

## What's New in v2.0

1. **GraphSAGE-3x Ensemble + Label-Smoothing + Risk Diffusion:** Upgraded from a single GraphSAGE (`0.9100` PR-AUC / `0.8034` F1 in v1.0) to a 3-seed bagged ensemble with L2 regularization, label smoothing, cosine LR decay, and 2-step risk diffusion — jumping to **`0.9864` PR-AUC** and **`0.9138` F1** on unseen rings, powering the **`0.9873` PR-AUC / `1.000` P@50** hybrid ensemble.
2. **Statistical Rigor:** Added **95% stratified bootstrap confidence intervals** (`n=250`) and an automated **5-stage feature ablation study** logged to [`reports/metrics.json`](reports/metrics.json).
3. **Real-Time Transaction Scoring Engine ([`scoring.py`](src/fraudgraph/scoring.py)):** Shared scoring logic exposed via `POST /api/v1/score` and `python -m fraudgraph score --json '...'`, returning `risk_score`, `risk_tier`, `recommended_action` (`AUTO_APPROVE`, `STEP_UP_MFA`, `MANUAL_REVIEW`, `BLOCK_AND_FILE_SAR`), signal decomposition, and reason codes.
4. **5-Tab Interactive Investigator Web Console ([`site/index.html`](site/index.html)):** Zero-CDN dark-mode web app featuring:
   - **Network Graph Explorer:** Pan/zoom/drag Canvas, hover tooltips, account search (`ACC_00517`), typology filters, infra-edge toggle, ring isolation, and per-node signal breakdown.
   - **Live Risk Scorer:** Interactive presets (*Normal Retail*, *Smurfing*, *Circular Layering*, *Mule Hub*, *Bust-Out*), sliders, live risk gauge, and ready-to-copy `curl` payload.
   - **Benchmarks & Ablations:** Interactive ROC/PR curve canvases, bootstrap CI table, ablation bars, and permutation feature importances.
   - **SAR Queue & Alerts:** Searchable/filterable investigator queue, ring SAR cards, and one-click **CSV/JSON export**.
   - **SQL Analytics Workbench:** Browse all 6 parameterized SQL queries from [`sql/typologies.sql`](sql/typologies.sql) alongside precomputed query result tables.
5. **Production Deployment Ready:** Added GitHub Pages workflow ([`pages.yml`](.github/workflows/pages.yml)), [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), [`render.yaml`](render.yaml), and [`railway.json`](railway.json).

---

## Architecture

```mermaid
flowchart LR
    A["Synthetic Multi-Typology Network<br/>(5 Fraud Typologies + Noise)"] --> B["SQLite Warehouse<br/>sql/schema.sql (FKs & Indexes)"]
    B --> C["Point-in-Time SQL Layer<br/>sql/features.sql (Window Functions)<br/>sql/typologies.sql (Recursive CTEs)"]
    B --> D["Sparse Graph Engine<br/>Tx + Shared Infra + Co-Refund<br/>PageRank, HITS, SCC, Cycles, PPMI+SVD"]
    C --> E["Feature Matrix (105 Signals)"]
    D --> E
    E --> F["Models (Train Days 0–19)<br/>GraphSAGE-3x + Risk Diffusion<br/>HistGradientBoosting · IF+LOF+MAD · SQL Rules"]
    F --> G["Hybrid Ensemble & Fiedler Rings<br/>SAR Packets · Reason Codes · Bootstrap CIs"]
    G --> H["Deployment Targets<br/>GitHub Pages (site/) · FastAPI + Docker<br/>Render Blueprint · Railway"]
```

---

## Detected Fraud Typologies & Visualizations

| All 22 Coordinated Fraud Rings | Typology Recall & Top Predictive Signals |
| :---: | :---: |
| ![Coordinated Fraud Network Overview](docs/images/fraud_network_overview.png) | ![Typology Detection Breakdown & Feature Importance](docs/images/typology_breakdown.png) |

| Daily Volume, Temporal Split & Structuring Spike | Ring Case Studies (Unseen Test Rings) |
| :---: | :---: |
| ![Temporal Burst & Structuring Patterns](docs/images/temporal_burst_patterns.png) | ![Circular Layering & Mule Funnel Case Studies](docs/images/ring_case_study.png) |

---

## Deployment

### Option A: Interactive Frontend on GitHub Pages (Free, Zero Servers)

The static bundle in [`site/`](site/) is automatically deployed by [`.github/workflows/pages.yml`](.github/workflows/pages.yml) on every push to `main`:

1. Open **Settings → Pages** in this repository.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. The live console publishes to **`https://satnamsinghvohra20-art.github.io/FraudGraph-AI/`**.

### Option B: Full FastAPI Backend + Live Scoring on Render / Railway / Docker

- **Render.com (1-Click Blueprint):** Connect this repo on Render; it detects [`render.yaml`](render.yaml) and builds [`Dockerfile`](Dockerfile) automatically with `/health` checks.
- **Railway:** Connect this repo; it detects [`railway.json`](railway.json) and deploys the containerized FastAPI service + web console.
- **Local Docker:**
  ```bash
  docker compose up --build
  # Web console: http://127.0.0.1:8000/
  # Swagger docs: http://127.0.0.1:8000/docs
  ```

---

## Quickstart (Local Python)

For the separate Streamlit prototype, follow [the MVP setup](mvp/README.md).
Use a separate virtual environment for each app because both import as `fraudgraph`.
The following commands run the main application.

```bash
git clone https://github.com/satnamsinghvohra20-art/FraudGraph-AI.git
cd FraudGraph-AI
python -m pip install -r requirements-full.txt
python -m pip install -e .

# 1. Run full pipeline (data -> SQLite -> SQL/Graph/GNN -> reports -> site/)
python -m fraudgraph run --config configs/default.yaml

# 2. Execute named SQL typology queries directly
python -m fraudgraph sql-report --query circular_layering_cycles --limit 10
python -m fraudgraph sql-report --query sar_queue_summary --limit 10

# 3. Score a single transaction event in real time
python -m fraudgraph score --json '{"amount": 9250, "tx_type": "cashout", "hour_of_day": 2, "is_international": true, "in_directed_cycle": true, "device_is_emulator": true, "device_shared_accounts": 5, "neighbor_avg_risk": 0.78}'

# 4. Run FastAPI server
python -m fraudgraph serve --host 127.0.0.1 --port 8000

# 5. Run full test suite
python -m unittest discover -s tests -v
```

### API Endpoints

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /` / `GET /dashboard` | Serves the 5-tab interactive Investigator Web Console |
| `GET /health` | Service version, database, and report readiness check |
| `POST /api/v1/score` | Real-time transaction/entity scoring returning score, tier, action, signals & reason codes |
| `GET /api/v1/summary` | Metrics JSON, 95% bootstrap CIs, ablation study, and ring discovery summary |
| `GET /api/v1/alerts?tier=CRITICAL&search=&limit=50` | Filtered alert queue backed by SQLite `v_alert_queue` |
| `GET /api/v1/rings` | Ranked SAR case packets |
| `GET /api/v1/accounts/{account_id}` | Account breakdown, reason codes, devices, and recent transactions |
| `GET /api/v1/sql-queries` | Catalog of named SQL scripts |
| `GET /api/v1/typologies/{name}` | Execute any analytical SQL typology query live |
| `GET /api/v1/export/alerts.csv` | Download alerts CSV |

---

## Project Structure

```text
FraudGraph-AI/
├── configs/default.yaml              # Reproducible dataset, GraphSAGE-3x, diffusion & tier config
├── sql/
│   ├── schema.sql                    # Normalized DDL schema, indexes & v_alert_queue view
│   ├── features.sql                  # Point-in-time SQL CTE & window-function feature extraction
│   └── typologies.sql                # Recursive-CTE cycles, smurfing, mule hubs, bust-out & SAR SQL
├── src/fraudgraph/
│   ├── data_generator.py             # Multi-typology synthetic financial network generator
│   ├── database.py                   # SQLite loader & named analytical SQL executor
│   ├── graph_engine.py               # Sparse graphs, PageRank, HITS, DFS cycles, PPMI+SVD, Fiedler bisection
│   ├── models.py                     # GraphSAGE-3x ensemble, risk diffusion, IF+LOF+MAD, GBDT & LogReg
│   ├── scoring.py                    # Shared real-time transaction scoring engine
│   ├── evaluation.py                 # ROC/PR-AUC, 95% bootstrap CIs, P/R@K & ring discovery metrics
│   ├── visualize.py                  # 5 dark-theme Matplotlib figures
│   ├── web_console.py                # 5-tab zero-CDN interactive Investigator Console & Pages bundler
│   ├── pipeline.py                   # Zero-leakage temporal train/test & ablation orchestration
│   ├── api.py                        # FastAPI REST service with CORS & live scoring
│   └── cli.py                        # `fraudgraph run | sql-report | score | serve`
├── site/                             # GitHub Pages deployment bundle (index.html, images/, .nojekyll)
├── reports/                          # Committed metrics, ablation, SAR packets, SQL workbench & dashboard
├── docs/images/                      # Publication-quality static plots
├── tests/                            # 12 unit & integration tests (incl. GraphSAGE finite-diff grad check)
├── Dockerfile                        # Production container image (Python 3.12-slim)
├── docker-compose.yml                # One-command local container run
├── render.yaml                       # Render Blueprint (1-click free web service)
├── railway.json                      # Railway deployment manifest
└── .github/workflows/                # CI (Python 3.11–3.13) & GitHub Pages deploy workflows
```

## Honest Limitations & Roadmap

- **Synthetic vs. Production Data:** Synthetic multi-typology networks validate zero-leakage temporal evaluation and inductive graph modeling; production AML deployments additionally face delayed chargebacks, entity-resolution errors, and regulatory threshold tuning.
- **Public Benchmark Connectors:** Future iterations can plug directly into public datasets (e.g., Elliptic Bitcoin, PaySim) and PostgreSQL/DuckDB warehouses.

## License

MIT License — see [LICENSE](LICENSE).
