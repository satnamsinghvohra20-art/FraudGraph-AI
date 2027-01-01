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
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r mvp/requirements.txt
```

Run commands from the repository root:
```powershell
$env:PYTHONPATH = "mvp"
streamlit run mvp/dashboard.py
```

API in a second terminal:
```powershell
$env:PYTHONPATH = "mvp"
uvicorn fraudgraph.api:app --app-dir mvp --reload
```
Open http://127.0.0.1:8000/docs.

Tests:
```powershell
$env:PYTHONPATH = "mvp"
pytest -q mvp/tests
```

## CSV schema
Required columns: `transaction_id, source_account, destination_account, amount, timestamp`. Timestamps should be parseable; amounts must be non-negative; transaction IDs must be unique.

## Limitations
This is a starter milestone, not a production AML platform. It has no authentication, persistent database, streaming ingestion, calibrated supervised model, GNN, provider integration or regulatory certification. Do not upload personal or confidential financial data to this demo. Add access controls, encryption, audit/retention policies, labelled chronological evaluation, model governance, human review and authorised data-provider integration before operational use.
