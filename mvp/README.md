# FraudGraph AI — Minimal Runnable MVP

An educational, CPU-first prototype for transaction anomaly screening and account-network exploration. It combines an Isolation Forest baseline with a directed account graph and an interactive Streamlit dashboard.

> **Important:** this is a decision-support prototype. An anomaly is not proof of fraud. The included dataset is synthetic and the app has no live bank connection.

## Features
- CSV validation with required-field, timestamp, duplicate-ID and negative-amount checks.
- Directed weighted account graph and connected-component summary.
- Isolation Forest anomaly scores (relative indicators, not fraud probabilities).
- Streamlit dashboard with alert table, risk distribution, network view and CSV export.
- FastAPI health and CSV analysis endpoints.
- Unit tests.

## Windows setup (PowerShell)
Use a dedicated environment to avoid importing the root application's package of the same name. From the repository root in PowerShell, run

```powershell
cd mvp
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m uvicorn fraudgraph.api:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window from the repository root, run

```powershell
cd mvp
Invoke-RestMethod http://127.0.0.1:8000/health
curl.exe -F "file=@data/sample/transactions.csv" http://127.0.0.1:8000/analyze
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

The bundled sample contains 20 transactions across 17 accounts in three groups.
Open http://127.0.0.1:8000/docs for the API. Streamlit runs the same engine locally.
If the upload route is missing, check that you are in `mvp` and run
`.\.venv\Scripts\python.exe -m pip show python-multipart`.

## CSV schema
Upload a UTF-8 CSV up to 10 MiB with at least one row. Identifiers are trimmed and leading zeros are preserved. Only the top 100 relationships by total amount are drawn. Metrics use the full graph.

Required columns: `transaction_id, source_account, destination_account, amount, timestamp`. Timestamps should be parseable; amounts must be non-negative; transaction IDs must be unique.

## Limitations
This is a starter milestone, not a production AML platform. It has no authentication, persistent database, streaming ingestion, calibrated supervised model, GNN, provider integration or regulatory certification. Do not upload personal or confidential financial data to this demo. Add access controls, encryption, audit/retention policies, labelled chronological evaluation, model governance, human review and authorised data-provider integration before operational use.
