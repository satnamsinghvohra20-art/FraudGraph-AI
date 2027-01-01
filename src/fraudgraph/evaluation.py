"""Evaluation metrics for imbalanced fraud detection and ring-level discovery."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def precision_recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> tuple[float, float]:
    """Compute Precision@K and Recall@K for ranked alert queues."""
    n = len(y_true)
    if n == 0 or k <= 0:
        return 0.0, 0.0
    k_eff = min(k, n)
    top_idx = np.argsort(-y_score, kind="mergesort")[:k_eff]
    tp = float(y_true[top_idx].sum())
    total_pos = float(y_true.sum())
    prec_k = tp / float(k_eff)
    rec_k = tp / total_pos if total_pos > 0 else 0.0
    return prec_k, rec_k


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 250,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute stratified 95% bootstrap confidence intervals for ROC-AUC and PR-AUC."""
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_score, dtype=np.float64)
    pos_idx = np.where(y_t == 1)[0]
    neg_idx = np.where(y_t == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2 or n_boot <= 0:
        return {"roc_auc_ci95": [0.0, 0.0], "pr_auc_ci95": [0.0, 0.0]}

    rng = np.random.default_rng(seed)
    roc_vals: list[float] = []
    pr_vals: list[float] = []
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        yt_b, ys_b = y_t[idx], y_s[idx]
        roc_vals.append(float(roc_auc_score(yt_b, ys_b)))
        pr_vals.append(float(average_precision_score(yt_b, ys_b)))

    return {
        "roc_auc_ci95": [round(float(np.quantile(roc_vals, 0.025)), 4), round(float(np.quantile(roc_vals, 0.975)), 4)],
        "pr_auc_ci95": [round(float(np.quantile(pr_vals, 0.025)), 4), round(float(np.quantile(pr_vals, 0.975)), 4)],
    }


def evaluate_binary(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.50,
    top_k_values: list[int] | None = None,
    bootstrap_samples: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute comprehensive binary ranking & threshold metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_score, dtype=np.float64)
    y_pred = (y_s >= threshold).astype(int)

    has_both = len(np.unique(y_t)) >= 2
    roc_auc = float(roc_auc_score(y_t, y_s)) if has_both else 0.0
    pr_auc = float(average_precision_score(y_t, y_s)) if has_both else 0.0

    # Select best F1 threshold purely for diagnostic reporting (keep fixed threshold separate)
    best_f1 = 0.0
    best_thr = threshold
    if has_both:
        precs, recs, thrs = precision_recall_curve(y_t, y_s)
        denom = np.maximum(precs[:-1] + recs[:-1], 1e-12)
        f1s = 2.0 * precs[:-1] * recs[:-1] / denom
        if len(f1s) > 0:
            idx = int(np.argmax(f1s))
            best_f1 = float(f1s[idx])
            best_thr = float(thrs[idx])

    out: dict[str, Any] = {
        "positives": int(y_t.sum()),
        "total": int(len(y_t)),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_t, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_t, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_t, y_pred, zero_division=0)), 4),
        "best_f1": round(best_f1, 4),
        "best_f1_threshold": round(best_thr, 4),
    }

    if bootstrap_samples > 0 and has_both:
        out.update(bootstrap_confidence_intervals(y_t, y_s, n_boot=bootstrap_samples, seed=seed))

    for k in top_k_values or [25, 50, 100]:
        pk, rk = precision_recall_at_k(y_t, y_s, int(k))
        out[f"precision_at_{k}"] = round(pk, 4)
        out[f"recall_at_{k}"] = round(rk, 4)

    return out


def compute_curves(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, list[float]]:
    """Return ROC and PR curve coordinates for plotting."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    return {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "precision": prec.tolist(),
        "recall": rec.tolist(),
    }


def compute_typology_breakdown(
    accounts_df: pd.DataFrame,
    risk_scores_0_100: np.ndarray,
    high_threshold: float = 42.0,
) -> dict[str, dict[str, Any]]:
    """Break down account-level detection rate and average risk score by typology."""
    df = accounts_df[["account_id", "ground_truth_typology", "ground_truth_fraud", "active_window"]].copy()
    df["risk_score"] = risk_scores_0_100
    df["flagged"] = (df["risk_score"] >= high_threshold).astype(int)

    breakdown: dict[str, dict[str, Any]] = {}
    for typology, grp in df.groupby("ground_truth_typology"):
        test_grp = grp[grp["active_window"] == "test"] if typology != "normal" else grp
        breakdown[str(typology)] = {
            "total_accounts": int(len(grp)),
            "flagged_accounts": int(grp["flagged"].sum()),
            "overall_rate": round(float(grp["flagged"].mean()), 4),
            "avg_risk_score": round(float(grp["risk_score"].mean()), 2),
            "test_accounts": int(len(test_grp)),
            "test_flagged": int(test_grp["flagged"].sum()),
            "test_rate": round(float(test_grp["flagged"].mean()), 4) if len(test_grp) > 0 else 0.0,
        }
    return breakdown


def compute_ring_detection_rate(
    accounts_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    min_alert_tier: str = "MEDIUM",
) -> dict[str, Any]:
    """Compute fraction of ground-truth fraud rings surfaced in the investigator alert queue."""
    tier_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
    min_rank = tier_order.get(min_alert_tier, 1)
    flagged_accounts = set(
        alerts_df[alerts_df["risk_tier"].map(lambda t: tier_order.get(t, 0)) >= min_rank]["account_id"].tolist()
    )

    ring_rows = accounts_df[accounts_df["ground_truth_ring_id"].notna()]
    total_rings = 0
    detected_rings = 0
    test_rings = 0
    test_detected = 0
    per_ring: list[dict[str, Any]] = []

    for rid, grp in ring_rows.groupby("ground_truth_ring_id"):
        total_rings += 1
        members = set(grp["account_id"].tolist())
        hits = len(members & flagged_accounts)
        ratio = hits / max(len(members), 1)
        is_detected = hits >= 2 or ratio >= 0.5
        window = str(grp["active_window"].iloc[0])
        if is_detected:
            detected_rings += 1
        if window == "test":
            test_rings += 1
            if is_detected:
                test_detected += 1
        per_ring.append(
            {
                "ring_id": str(rid),
                "typology": str(grp["ground_truth_typology"].iloc[0]),
                "window": window,
                "members": len(members),
                "flagged_members": hits,
                "member_recall": round(ratio, 4),
                "detected": is_detected,
            }
        )

    return {
        "total_rings": total_rings,
        "detected_rings": detected_rings,
        "overall_ring_detection_rate": round(detected_rings / max(total_rings, 1), 4),
        "test_rings": test_rings,
        "test_detected_rings": test_detected,
        "test_ring_detection_rate": round(test_detected / max(test_rings, 1), 4),
        "rings": per_ring,
    }
