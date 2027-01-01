"""Shared real-time transaction / account risk scoring engine.

Used by FastAPI `POST /api/v1/score`, CLI `fraudgraph score`, and unit tests.
Produces deterministic, explainable risk scores (0–100), tiers, signal breakdowns,
reason codes, and recommended investigator actions without needing a GPU.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field


class TransactionScoreRequest(BaseModel):
    """Input payload describing a candidate transaction and entity/graph context."""

    amount: float = Field(..., gt=0, description="Transaction amount in USD")
    tx_type: str = Field(default="wire", pattern="^(p2p|wire|ach|card|refund|cashout)$")
    hour_of_day: int = Field(default=14, ge=0, le=23)
    is_international: bool = Field(default=False)
    reporting_threshold: float = Field(default=10000.0, gt=0)
    structuring_24h_count: int = Field(default=0, ge=0)
    device_is_emulator: bool = Field(default=False)
    device_shared_accounts: int = Field(default=1, ge=1)
    in_directed_cycle: bool = Field(default=False)
    pass_through_ratio: float = Field(default=0.1, ge=0.0, le=10.0)
    refund_to_card_ratio: float = Field(default=0.0, ge=0.0, le=5.0)
    dormancy_days_before_tx: float = Field(default=1.0, ge=0.0)
    credit_utilization_24h: float = Field(default=0.15, ge=0.0, le=5.0)
    neighbor_avg_risk: float = Field(default=0.08, ge=0.0, le=1.0)
    pagerank_percentile: float = Field(default=0.50, ge=0.0, le=1.0)
    unique_in_senders_24h: int = Field(default=0, ge=0)


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))


def score_transaction_event(req: TransactionScoreRequest) -> dict[str, Any]:
    """Compute an explainable real-time fraud risk assessment for a single event."""
    is_night = req.hour_of_day >= 22 or req.hour_of_day <= 5
    is_structuring_amt = (0.75 * req.reporting_threshold) <= req.amount < req.reporting_threshold
    is_high_risk_rail = req.tx_type in ("cashout", "wire", "refund")

    # 1. SQL / Behavioral pattern score
    sql_raw = 0.0
    if is_structuring_amt:
        sql_raw += 0.34
    if req.structuring_24h_count >= 2:
        sql_raw += min(0.45, 0.16 * req.structuring_24h_count)
    if req.credit_utilization_24h >= 0.70 and req.dormancy_days_before_tx >= 6.0:
        sql_raw += 0.55
    if req.refund_to_card_ratio >= 0.45:
        sql_raw += 0.42
    if is_night and req.is_international:
        sql_raw += 0.25
    elif is_night or req.is_international:
        sql_raw += 0.10
    if is_high_risk_rail and req.amount >= 2000.0:
        sql_raw += 0.10
    sql_score = min(1.0, sql_raw)

    # 2. Structural Graph & Infrastructure score
    graph_raw = 0.0
    if req.in_directed_cycle:
        graph_raw += 0.56
    if req.device_is_emulator and req.device_shared_accounts >= 3:
        graph_raw += 0.52
    elif req.device_shared_accounts >= 4:
        graph_raw += 0.22
    if req.unique_in_senders_24h >= 4 and 0.70 <= req.pass_through_ratio <= 1.25:
        graph_raw += 0.48
    elif req.pass_through_ratio >= 0.85 and req.tx_type == "cashout":
        graph_raw += 0.28
    graph_raw += 0.16 * max(0.0, req.pagerank_percentile - 0.65) / 0.35
    graph_score = min(1.0, graph_raw)

    # 3. Neighborhood / GNN-style risk propagation score
    gnn_logit = (
        -2.75
        + 2.85 * req.neighbor_avg_risk
        + 2.15 * graph_score
        + 1.85 * sql_score
        + (0.75 if req.in_directed_cycle else 0.0)
        + (0.65 if req.device_is_emulator and req.device_shared_accounts >= 3 else 0.0)
    )
    gnn_prob = _sigmoid(gnn_logit)

    # 4. Unsupervised anomaly proxy
    unsup_score = min(
        1.0,
        0.10
        + 0.26 * (1.0 if is_night else 0.0)
        + 0.22 * min(req.credit_utilization_24h / 1.2, 1.0)
        + 0.22 * min(req.device_shared_accounts / 6.0, 1.0)
        + 0.20 * min(req.amount / 12000.0, 1.0) * (1.0 if is_high_risk_rail else 0.4),
    )

    # Weighted fusion aligned with FraudGraph Hybrid Ensemble
    final_prob = (
        0.38 * gnn_prob
        + 0.28 * graph_score
        + 0.20 * sql_score
        + 0.14 * unsup_score
    )
    risk_score = round(max(0.0, min(100.0, final_prob * 100.0)), 2)

    if risk_score >= 80.0:
        tier = "CRITICAL"
        action = "BLOCK_AND_FILE_SAR"
    elif risk_score >= 62.0:
        tier = "HIGH"
        action = "MANUAL_REVIEW"
    elif risk_score >= 42.0:
        tier = "MEDIUM"
        action = "STEP_UP_MFA"
    else:
        tier = "LOW"
        action = "AUTO_APPROVE"

    reason_codes: list[str] = []
    if req.in_directed_cycle:
        reason_codes.append("CIRCULAR_CYCLE_DETECTED")
    if is_structuring_amt or req.structuring_24h_count >= 2:
        reason_codes.append("STRUCTURING_BELOW_THRESHOLD")
    if req.unique_in_senders_24h >= 4 and 0.70 <= req.pass_through_ratio <= 1.25:
        reason_codes.append("RAPID_PASS_THROUGH_MULE")
    if req.device_is_emulator and req.device_shared_accounts >= 3:
        reason_codes.append("SHARED_EMULATOR_CLUSTER")
    if req.refund_to_card_ratio >= 0.45:
        reason_codes.append("COLLUSIVE_REFUND_CYCLING")
    if req.credit_utilization_24h >= 0.70 and req.dormancy_days_before_tx >= 6.0:
        reason_codes.append("DORMANT_BUST_OUT_SPIKE")
    if req.neighbor_avg_risk >= 0.50:
        reason_codes.append("HIGH_GNN_RISK_NEIGHBORHOOD")
    if is_night and req.is_international:
        reason_codes.append("NIGHT_INTL_VELOCITY")
    if not reason_codes:
        reason_codes.append("NORMAL_TRANSACTION_PROFILE")

    return {
        "risk_score": risk_score,
        "risk_tier": tier,
        "recommended_action": action,
        "signals": {
            "gnn_message_passing": round(gnn_prob, 4),
            "graph_topology": round(graph_score, 4),
            "sql_behavioral": round(sql_score, 4),
            "unsupervised_anomaly": round(unsup_score, 4),
        },
        "reason_codes": reason_codes,
    }


def score_transaction_batch(events: list[TransactionScoreRequest]) -> dict[str, Any]:
    """Score a batch of candidate transaction events and summarize tier distribution."""
    if len(events) > 500:
        raise ValueError("Batch size limit is 500 events per request.")
    results = [score_transaction_event(ev) for ev in events]
    tier_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for r in results:
        tier_counts[r["risk_tier"]] += 1
    avg_score = round(sum(r["risk_score"] for r in results) / max(len(results), 1), 2)
    return {
        "count": len(results),
        "avg_risk_score": avg_score,
        "tier_counts": tier_counts,
        "results": results,
    }
