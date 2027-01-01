"""Read-only merchant snapshots. No payment mutation or local financial storage."""
import base64
from collections import Counter
from datetime import datetime, timezone
import http.client
import json
import os
import secrets
import time
from typing import Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
from pydantic import BaseModel, Field
from sklearn.ensemble import IsolationForest

router = APIRouter()
MODES = ("test", "live")


def credentials(mode: str) -> tuple[str, str, str]:
    prefix = "RAZORPAY_" + mode.upper()
    return (os.getenv(prefix + "_KEY_ID", "").strip(),
            os.getenv(prefix + "_KEY_SECRET", "").strip(),
            os.getenv("FRAUDGRAPH_" + mode.upper() + "_TOKEN", "").strip())


def configured(mode: str) -> bool:
    key, secret, token = credentials(mode)
    return bool(key.startswith("rzp_" + mode + "_") and secret and token.isascii()
                and len(token) >= 32 and token not in (key, secret, credentials(
                    "test" if mode == "live" else "live")[2]))


@router.get("/api/v1/sources")
def sources() -> JSONResponse:
    return JSONResponse({mode: configured(mode) for mode in MODES},
                        headers={"Cache-Control": "no-store"})


def fetch_page(key: str, secret: str, start: int, end: int, skip: int) -> list:
    """Use a fixed TLS host. Never follow redirects with merchant credentials."""
    params = urlencode({"from": start, "to": end, "count": 100, "skip": skip})
    auth = base64.b64encode(f"{key}:{secret}".encode()).decode()
    client = http.client.HTTPSConnection("api.razorpay.com", timeout=7)
    try:
        client.request("GET", "/v1/payments?" + params,
                       headers={"Authorization": "Basic " + auth, "Accept": "application/json"})
        response = client.getresponse()
        if response.status == 429:
            raise HTTPException(429, "Razorpay rate limit reached. Retry later.")
        if response.status in (401, 403):
            raise HTTPException(502, "Razorpay rejected the server credentials. Check the selected mode.")
        if response.status != 200:
            raise HTTPException(502, "Razorpay could not return the requested payments.")
        data = json.loads(response.read(4_000_000))
        rows = data["items"]
        if not isinstance(rows, list) or len(rows) > 100:
            raise ValueError
        return rows
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        raise HTTPException(502, "Could not read the Razorpay response. No snapshot loaded.") from None
    finally:
        client.close()


@router.get("/api/v1/merchant/{mode}")
def merchant(mode: Literal["test", "live"], hours: Literal["1", "24", "168", "720"] = "24",
             authorization: str | None = Header(default=None)) -> JSONResponse:
    if not configured(mode):
        raise HTTPException(503, "This mode is not configured on the server.")
    key, secret, token = credentials(mode)
    if not secrets.compare_digest((authorization or "").encode(), ("Bearer " + token).encode()):
        raise HTTPException(401, "Use the workspace access token for the selected mode.")
    end = int(time.time())
    start = end - int(hours) * 3600
    seen = set()
    aliases = {}
    payments = []
    skipped = Counter()
    for skip in range(0, 1100, 100):
        batch = fetch_page(key, secret, start, end, skip)
        if skip == 1000 and batch:
            raise HTTPException(422, "More than 1,000 payments. Select a shorter period or use CSV.")
        for item in batch:
            try:
                ref = item["id"]
                if not isinstance(ref, str) or not ref.startswith("pay_"):
                    raise ValueError
                if ref in seen:
                    continue
                seen.add(ref)
                if item["currency"] != "INR":
                    skipped["non_inr"] += 1
                    continue
                amount, created = item["amount"], item["created_at"]
                refunded = item.get("amount_refunded") or 0
                if not (type(amount) is int and 0 < amount <= 10**12
                        and type(refunded) is int and 0 <= refunded <= amount
                        and type(created) is int and start <= created <= end
                        and isinstance(item["status"], str)):
                    raise ValueError
                identity = next(((field, item[field]) for field in ("customer_id", "vpa", "card_id")
                                 if item.get(field)), None)
                payer = aliases.setdefault(identity, f"Payer {len(aliases)+1}") if identity else None
                payments.append({"ref": ref, "amount": amount, "refunded": refunded,
                                 "status": item["status"], "method": item.get("method") or "unknown",
                                 "from": payer, "to": "Merchant", "ms": created * 1000})
            except (ValueError, KeyError, TypeError, AttributeError):
                raise HTTPException(502, "Unexpected payment record. Snapshot discarded.") from None
        if len(batch) < 100:
            break
    return JSONResponse({"mode": mode, "start": start, "end": end, "payments": payments,
                         "non_inr": skipped["non_inr"],
                         "retrieved": datetime.now(timezone.utc).isoformat()},
                        headers={"Cache-Control": "private, no-store", "Vary": "Authorization"})


class Features(BaseModel):
    rows: list[tuple[float, float, float, float]] = Field(min_length=20, max_length=25000)


@router.post("/api/v1/review/outliers")
def outliers(data: Features) -> JSONResponse:
    features = np.asarray(data.rows, dtype=float)
    if not np.isfinite(features).all() or (features < 0).any() or (features > 1e9).any():
        raise HTTPException(422, "Invalid feature values.")
    model = IsolationForest(n_estimators=100, random_state=42, n_jobs=1)
    scores = -model.fit(np.log1p(features)).score_samples(np.log1p(features))
    return JSONResponse({"scores": scores.round(5).tolist()},
                        headers={"Cache-Control": "no-store"})
