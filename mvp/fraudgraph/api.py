from fastapi import FastAPI, UploadFile, File, HTTPException
import pandas as pd
from io import BytesIO
from .engine import validate_transactions, score_transactions, network_summary

app = FastAPI(title="FraudGraph AI API", version="0.1.0", description="Demo fraud-risk decision support; not proof of fraud.")

@app.get("/health")
def health():
    return {"status": "ok", "mode": "demo_or_user_supplied_data", "live_bank_connection": False}

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Upload a CSV file")
    try:
        content = await file.read()
        if len(content) > 10 * 1024 * 1024:
            raise HTTPException(413, "File exceeds 10 MB limit")
        df = validate_transactions(pd.read_csv(BytesIO(content)))
        scored = score_transactions(df)
        return {"summary": network_summary(df), "alerts": scored.head(100).to_dict(orient="records"), "total_transactions": len(df), "data_mode": "uploaded_csv"}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc
