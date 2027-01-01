# FraudGraph AI

> **Detects coordinated financial fraud using transaction patterns, analytical SQL, graph algorithms, spectral embeddings, and a pure-NumPy/SciPy GraphSAGE GNN.**

[![CI](https://github.com/satnamsinghvohra20-art/FraudGraph-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/satnamsinghvohra20-art/FraudGraph-AI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-SQLite%20CTEs%20%26%20Window%20Functions-003B57?logo=sqlite&logoColor=white)
![Graph ML](https://img.shields.io/badge/Graph%20ML-GraphSAGE%20%2B%20PPMI%20SVD-f43f5e)
![License](https://img.shields.io/badge/License-MIT-22c55e)

FraudGraph AI is an end-to-end, reproducible anti-money-laundering (AML) and coordinated fraud-ring detection system built around three core skills: **Python**, **Graph ML**, and **SQL**. Instead of scoring transactions in isolation, it constructs a multi-layer financial network (account-to-account transfers, shared emulator/device infrastructure, and collusive merchant refund links), extracts point-in-time SQL behavioral features and recursive-CTE typology alerts, trains an ensemble combining a **2-layer inductive GraphSAGE GNN**, **Gradient Boosting**, **Unsupervised Graph Anomaly Detection**, and **SQL rules**, and evaluates strictly on **unseen future fraud rings** with zero temporal leakage.

---

## Key Results (Unseen Temporal Test Rings)

Evaluated strictly on **1,526 accounts** (`1,465` normal + **`61` unseen fraud accounts** across **10 brand-new fraud rings** activating in Days 20–29). Supervised models are trained solely on observable transactions and device links from **Days 0–19** (`74` fraud accounts).

| Model | ROC-AUC | PR-AUC | F1 @ 0.50 | Precision | Recall | P@50 | R@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SQL Rules Only | 0.8822 | 0.6231 | 0.4966 | 0.4286 | 0.5902 | 0.7000 | 0.5738 |
| Unsupervised Graph Anomaly (IF + LOF + MAD) | 0.9722 | 0.7639 | 0.4953 | 0.3464 | 0.8689 | 0.7400 | 0.6066 |
| Tabular Logistic Regression (SQL only) | 0.9962 | 0.9176 | 0.8092 | 0.7571 | 0.8689 | 0.9000 | 0.7377 |
| Tabular GBDT (SQL only) | 0.9926 | 0.9206 | 0.8522 | 0.9074 | 0.8033 | 0.9200 | 0.7541 |
| GraphSAGE GNN (2-Layer, Pure NumPy/SciPy) | 0.9936 | 0.9100 | 0.8034 | 0.8393 | 0.7705 | 0.9200 | 0.7541 |
| Graph GBDT (SQL + Graph + PPMI Embeddings) | **0.9986** | 0.9708 | 0.8871 | 0.8730 | 0.9016 | **0.9600** | **0.7869** |
| **FraudGraph Hybrid Ensemble** | 0.9982 | **0.9728** | **0.9421** | **0.9500** | **0.9344** | **0.9600** | **0.7869** |

- **Overall Ring Discovery Rate:** **22 / 22 (100.0%)** ground-truth fraud rings surfaced (`19` cohesive candidate rings isolated via strong-edge components + Fiedler spectral bisection)
- **Unseen Test Ring Detection Rate:** **10 / 10 (100.0%)** future rings activating after Day 20 detected
- **Normal Account False Positive Rate:** **0.55%** (`8 / 1,465` normal accounts above MEDIUM threshold `42/100`)
- **Dataset Scale:** `1,600` accounts (`retail`, `business`, `payroll`), `220` merchants, `1,162` devices/IPs, `85` legitimate shared households, `17,379` transactions over 30 days
- **GraphSAGE Training Loss:** `1.1199 → 0.0176` (exact analytical backpropagation verified against central finite-difference gradients in [`tests/test_graph_and_gnn.py`](tests/test_graph_and_gnn.py))

![Model Comparison on Unseen Temporal Test Rings](docs/images/model_comparison.png)

---

## Architecture

```mermaid
flowchart LR
    A["Synthetic Multi-Typology Network<br/>(5 Fraud Typologies + Noise)"] --> B["SQLite Warehouse<br/>sql/schema.sql (FKs & Indexes)"]
    B --> C["Point-in-Time SQL Layer<br/>sql/features.sql (Window Functions)<br/>sql/typologies.sql (Recursive CTEs)"]
    B --> D["Sparse Graph Engine<br/>Directed Tx + Shared Infra + Co-Refund<br/>PageRank, HITS, SCC, DFS Cycles, PPMI+SVD"]
    C --> E["Feature Matrix & Risk Signals"]
    D --> E
    E --> F["Models (Train Days 0–19)<br/>2-Layer GraphSAGE GNN (NumPy/SciPy)<br/>HistGradientBoosting · IF+LOF+MAD · SQL Rules"]
    F --> G["Hybrid Ensemble & Ring Discovery<br/>Fiedler Spectral Bisection + Reason Codes"]
    G --> H["Outputs<br/>SAR Packets · SQLite Alert Queue<br/>FastAPI REST API · Interactive HTML Dashboard"]
```

---

## Detected Fraud Typologies & Visualizations

FraudGraph AI models **five distinct coordinated financial fraud patterns** mixed with realistic camouflage transfers, legitimate high-volume business/payroll accounts, legitimate contractor sub-threshold payments, and 85 legitimate shared-Wi-Fi households (so naive rules generate real false positives):

1. **Circular Layering (`circular_layering`)** — 4–6 hop round-trip transfer loops with fee decay and chord shortcuts inside tight time windows.
2. **Mule Funnel / Smurfing (`mule_funnel`)** — Multiple feeders structuring deposits just below the `$10,000` reporting limit into mule hubs that rapidly drain to cash-out exits.
3. **Shared-Infrastructure Cluster (`shared_infra_cluster`)** — Synthetic-ID / ATO clusters sharing emulator devices and high-risk IP prefixes with night-time cash-outs.
4. **Collusive Merchant (`collusive_merchant`)** — Coordinated card-purchase and matched-refund cycling around collusive merchants plus P2P settlement.
5. **Bust-Out Syndicate (`bust_out_syndicate`)** — Long-dormant accounts simultaneously reactivated on a shared emulator for near-limit credit bursts.

| All 22 Coordinated Fraud Rings | Typology Recall & Top Predictive Signals |
| :---: | :---: |
| ![Coordinated Fraud Network Overview](docs/images/fraud_network_overview.png) | ![Typology Detection Breakdown & Feature Importance](docs/images/typology_breakdown.png) |

| Daily Volume, Temporal Split & Structuring Spike | Ring Case Studies (Unseen Test Rings) |
| :---: | :---: |
| ![Temporal Burst & Structuring Patterns](docs/images/temporal_burst_patterns.png) | ![Circular Layering & Mule Funnel Case Studies](docs/images/ring_case_study.png) |

> Notice in the right panel of `typology_breakdown.png` that the top 4 predictors span **both SQL and Graph ML**: `sql_typology_score`, `graph_nbr_credit_util`, `graph_pagerank_dir`, and `graph_nbr_structuring`. Both `retail` and `business` accounts participate in rings so models cannot rely on account-type shortcuts.

---

## SQL Analytics Highlights

All SQL lives in standalone, parameterized files under [`sql/`](sql/) (SQLite 3.35+, portable to PostgreSQL/DuckDB with minimal type edits):

- **[`sql/schema.sql`](sql/schema.sql):** Normalized relational schema (`accounts`, `merchants`, `devices`, `transactions`, `account_device_links`, `fraud_rings`, `model_runs`, `fraud_alerts`), foreign-key constraints, covering indexes, and the `v_alert_queue` investigator view.
- **[`sql/features.sql`](sql/features.sql):** Multi-CTE point-in-time feature extraction using `LAG`, rolling `RANGE BETWEEN 1.0 PRECEDING` 24-hour outflow/count windows, pass-through ratios, night/international ratios, refund-to-card ratios, dormancy gaps, credit-limit utilization, and device fan-out (`first_seen_ts <= :cutoff_ts` prevents future leakage).
- **[`sql/typologies.sql`](sql/typologies.sql):** Six standalone detection queries including:
  - `circular_layering_cycles`: **Recursive CTE** detecting 3–5 hop directed cycles returning to origin within 72 hours with amount retention bounds (`19` hits on full run; `140` canonical 3–6 hop cycles via Python DFS).
  - `smurfing_structuring`: Rolling 48-hour sub-threshold aggregation (`$7,500–$9,950`) crossing `1.5×` the reporting threshold (`8` hits).
  - `mule_funnel_hubs`: Fan-in / fan-out pass-through ratio (`0.72–1.18`) hubs (`11` hits).
  - `shared_device_rings`: SQL self-join cluster projection (`is_emulator` distinguished from normal shared devices).
  - `collusive_merchants`: Merchant-level refund-rate anomaly query (`4` hits — all 4 collusive merchants).
  - `bust_out_reactivation`: `LAG` dormancy-gap + credit utilization burst detector.
  - `sar_queue_summary`: Executive ring-level SAR triage summary.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/satnamsinghvohra20-art/FraudGraph-AI.git
cd FraudGraph-AI
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e .
```

*(Zero heavy deep-learning or graph-framework dependencies required — runs cleanly on Python 3.10–3.13 CPU.)*

### 2. Run the Full Pipeline

```bash
python -m fraudgraph run --config configs/default.yaml
```

This deterministically generates the dataset, loads `data/fraudgraph.db`, executes SQL feature & typology queries, builds sparse multi-layer graphs and PPMI+SVD embeddings, trains all models on Days 0–19, evaluates on unseen test rings (Days 20–29), persists alerts into SQLite, and outputs:

- `reports/metrics.json` — full benchmark metrics, typology breakdown, ring detection rate, top permutation features
- `reports/sar_summary.md` & `reports/sar_packets.json` — top investigator-ready SAR case packets with explainable reason codes
- `reports/alerts.csv` — top 300 ranked alerts with signal decomposition
- `reports/dashboard.html` — **self-contained offline interactive Canvas graph explorer** (filter by typology, pan/zoom, click nodes to inspect signal bars & reason codes, highlight detected rings)
- `docs/images/*.png` — all five high-resolution visualizations

### 3. Run Named SQL Typology Queries

```bash
python -m fraudgraph sql-report --query circular_layering_cycles --limit 10
python -m fraudgraph sql-report --query mule_funnel_hubs --limit 10
python -m fraudgraph sql-report --query collusive_merchants --limit 10
python -m fraudgraph sql-report --query sar_queue_summary --limit 15
```

### 4. Launch the FastAPI Service (Optional)

```bash
pip install ".[api]"
python -m fraudgraph serve --host 127.0.0.1 --port 8000
```

| Endpoint | Description |
| :--- | :--- |
| `GET /health` | Service, database, and report readiness check |
| `GET /api/v1/summary` | Full metrics JSON and ring discovery summary |
| `GET /api/v1/alerts?tier=CRITICAL&limit=50` | Filtered investigator alert queue from `v_alert_queue` |
| `GET /api/v1/rings` | Ranked SAR case packets for detected rings |
| `GET /api/v1/accounts/{account_id}` | Account risk breakdown, reason codes, devices, and recent transactions |
| `GET /api/v1/typologies/{name}` | Execute any named analytical SQL query live |
| `GET /dashboard` | Serve the interactive HTML5 Canvas fraud ring explorer |

### 5. Run the Test Suite

```bash
python -m unittest discover -s tests -v
```

Covers deterministic multi-typology generation, SQLite schema/FK integrity, all six analytical SQL queries, PageRank/cycle/clustering/PPMI correctness, **exact central finite-difference gradient checking of the NumPy GraphSAGE GNN**, Fiedler ring clustering, full end-to-end smoke execution, and FastAPI handler validation.

---

## Project Structure

```text
FraudGraph-AI/
├── configs/
│   └── default.yaml              # Reproducible dataset, graph, model, and alert-tier config
├── sql/
│   ├── schema.sql                # Normalized DDL schema, indexes, and v_alert_queue view
│   ├── features.sql              # Point-in-time SQL CTE & window-function feature extraction
│   └── typologies.sql            # Recursive-CTE cycles, smurfing, mule hubs, bust-out & SAR SQL
├── src/fraudgraph/
│   ├── data_generator.py         # Multi-typology synthetic financial network generator
│   ├── database.py               # SQLite loader & named analytical SQL executor
│   ├── graph_engine.py           # Sparse graphs, PageRank, HITS, DFS cycles, PPMI+SVD, Fiedler bisection
│   ├── models.py                 # Pure-NumPy 2-layer GraphSAGE GNN, IF+LOF+MAD, GBDT & LogReg baselines
│   ├── evaluation.py             # ROC-AUC, PR-AUC, Precision/Recall@K, typology & ring detection metrics
│   ├── visualize.py              # Publication-quality plots & self-contained interactive HTML dashboard
│   ├── pipeline.py               # Zero-leakage temporal train/test orchestration & SAR exports
│   ├── api.py                    # FastAPI REST endpoints
│   └── cli.py                    # `fraudgraph run | sql-report | serve` CLI
├── tests/
│   ├── test_data_and_sql.py      # Generator determinism & SQL typology tests
│   ├── test_graph_and_gnn.py     # Graph algorithms & GraphSAGE finite-difference gradient check
│   └── test_pipeline_and_api.py  # End-to-end pipeline smoke test & API checks
├── reports/                      # Committed verified summary metrics, SAR report & HTML dashboard
├── docs/images/                  # Generated publication-quality figures
├── .github/workflows/ci.yml      # GitHub Actions CI across Python 3.11–3.13
├── pyproject.toml
├── requirements.txt
└── LICENSE                       # MIT License
```

---

## Sample SAR Output

From [`reports/sar_summary.md`](reports/sar_summary.md):

- **`DRING_003`** — 8 Accounts | Max Risk `99.6/100` | Internal Volume `$81,098.94` | `17` tx edges, `16` shared-device/IP links | Indicators: `CIRCULAR_CYCLE_DETECTED`, `DORMANT_BUST_OUT_SPIKE`, `HIGH_GNN_RISK_NEIGHBORHOOD`, `ANOMALOUS_GRAPH_TOPOLOGY`
- **`DRING_006`** — 5 Accounts | Max Risk `99.6/100` | Internal Volume `$24,107.53` | `9` tx edges, `10` shared-device/IP links | Indicators: `SHARED_EMULATOR_CLUSTER`, `DORMANT_BUST_OUT_SPIKE`, `HIGH_GNN_RISK_NEIGHBORHOOD`, `ANOMALOUS_GRAPH_TOPOLOGY`
- **`DRING_009`** — 8 Accounts | Max Risk `99.2/100` | Internal Volume `$213,673.14` | Indicators: `DORMANT_BUST_OUT_SPIKE`, `HIGH_GNN_RISK_NEIGHBORHOOD`, `STRUCTURING_BELOW_THRESHOLD`

---

## Honest Limitations & Roadmap

- **Synthetic vs. Production Data:** Real-world bank/card networks (e.g., PaySim, Elliptic Bitcoin, IEEE-CIS, or proprietary AML logs) carry noisier labels, delayed chargebacks, and entity-resolution errors; synthetic evaluation validates pipeline integrity and inductive graph reasoning rather than real-world precision guarantees.
- **GraphSAGE Regularization on Small Label Sets:** With only `74` positive training accounts, the standalone 2-layer GraphSAGE slightly trails Graph-GBDT (`0.910` vs. `0.971` PR-AUC), while combining GraphSAGE message-passing signals with GBDT, unsupervised graph anomalies, and SQL rules yields the strongest overall F1 (**`0.942`**) and PR-AUC (**`0.973`**).
- **Planned Extensions:** Add a connector for public benchmark datasets (e.g., Elliptic / PaySim), temporal attention (TGN/TGAT-style time encoding), and PostgreSQL/DuckDB dialect tests.

## License

MIT License — see [LICENSE](LICENSE).
