from fastapi import FastAPI, UploadFile, File, HTTPException
import json
from io import BytesIO
from .engine import MAX_BYTES, read_transactions, score_transactions, network_summary

app = FastAPI(title="FraudGraph AI API", version="0.1.0", description="Demo fraud-risk decision support; not proof of fraud.")

@app.get("/health")
def health():
    return {"status": "ok", "mode": "demo_or_user_supplied_data", "live_bank_connection": False}

@app.post("/analyze")
def analyze(file: UploadFile = File(...)) -> dict:
    """Run blocking parsing and inference in FastAPI's worker thread."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Upload a CSV file")
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "File exceeds 10 MiB limit")
    try:
        df = read_transactions(BytesIO(content))
    except (ValueError, OverflowError) as exc:
        raise HTTPException(400, "Invalid CSV. Check headers, IDs, amounts and timestamps.") from exc

    scored = score_transactions(df)
    return {
        "summary": network_summary(df),
        "alerts": json.loads(scored.head(100).to_json(orient="records", date_format="iso")),
        "total_transactions": len(df),
        "data_mode": "uploaded_csv",
    }
