from __future__ import annotations
from typing import BinaryIO

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

REQUIRED = {"transaction_id", "source_account", "destination_account", "amount", "timestamp"}

IDENTIFIERS = ("transaction_id", "source_account", "destination_account")
MAX_BYTES = 10 * 1024 * 1024


def read_transactions(stream: BinaryIO) -> pd.DataFrame:
    """Keep account codes such as 001 and NA intact across both interfaces."""
    frame = pd.read_csv(stream, dtype=str, keep_default_na=False)
    return validate_transactions(frame)


def validate_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("CSV must contain at least one transaction")
    df = frame.copy()
    for column in IDENTIFIERS:
        df[column] = df[column].astype("string").str.strip().replace("", pd.NA)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True, format="mixed")
    if df[list(REQUIRED)].isnull().any().any():
        raise ValueError("Required fields contain missing or invalid values")
    if not np.isfinite(df["amount"]).all():
        raise ValueError("Amounts must be finite")
    if (df["amount"] < 0).any():
        raise ValueError("Transaction amounts cannot be negative")
    if df["transaction_id"].duplicated().any():
        raise ValueError("transaction_id values must be unique")
    df["source_account"] = df["source_account"].astype(str)
    df["destination_account"] = df["destination_account"].astype(str)
    return df.sort_values("timestamp").reset_index(drop=True)

def build_graph(df: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    for row in df.itertuples(index=False):
        src, dst = str(row.source_account), str(row.destination_account)
        graph.add_node(src, kind="account")
        graph.add_node(dst, kind="account")
        if graph.has_edge(src, dst):
            graph[src][dst]["amount"] += float(row.amount)
            graph[src][dst]["transactions"] += 1
        else:
            graph.add_edge(src, dst, amount=float(row.amount), transactions=1)
    return graph

def score_transactions(df: pd.DataFrame, contamination: float = 0.08) -> pd.DataFrame:
    """Unsupervised baseline. Scores are anomaly indicators, not fraud probabilities."""
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be in (0, 0.5]")
    df = validate_transactions(df)
    graph = build_graph(df)
    out_degree = dict(graph.out_degree())
    in_degree = dict(graph.in_degree())
    features = pd.DataFrame({
        "log_amount": np.log1p(df["amount"].astype(float)),
        "source_out_degree": df["source_account"].map(out_degree).fillna(0),
        "destination_in_degree": df["destination_account"].map(in_degree).fillna(0),
    })
    scaled = StandardScaler().fit_transform(features)
    model = IsolationForest(n_estimators=150, contamination=contamination, random_state=42)
    model.fit(scaled)
    raw = -model.score_samples(scaled)
    low, high = float(raw.min()), float(raw.max())
    risk = (raw - low) / (high - low) if high > low else raw * 0
    out = df.copy()
    out["anomaly_score"] = risk.round(4)
    out["risk_level"] = pd.cut(risk, [-0.001, 0.55, 0.8, 1.001], labels=["LOW", "MEDIUM", "HIGH"]).astype(str)
    out["explanation"] = [
        f"Amount ₹{a:,.2f}; source outgoing links: {int(od)}; destination incoming links: {int(ideg)}. Review in context."
        for a, od, ideg in zip(df.amount, features.source_out_degree, features.destination_in_degree)
    ]
    return out.sort_values("anomaly_score", ascending=False).reset_index(drop=True)

def network_summary(df: pd.DataFrame) -> dict:
    graph = build_graph(validate_transactions(df))
    components = sorted((sorted(c) for c in nx.weakly_connected_components(graph)), key=len, reverse=True)
    return {
        "accounts": graph.number_of_nodes(),
        "directed_relationships": graph.number_of_edges(),
        "connected_groups": len(components),
        "largest_group_accounts": len(components[0]) if components else 0,
        "largest_groups": [c for c in components[:10]],
    }
