from pathlib import Path
import pandas as pd
import pytest
from fraudgraph.engine import validate_transactions, build_graph, score_transactions, network_summary

@pytest.fixture
def sample():
    return pd.read_csv(Path(__file__).resolve().parents[1] / "data/sample/transactions.csv")

def test_validate_and_graph(sample):
    clean = validate_transactions(sample)
    graph = build_graph(clean)
    assert len(clean) == 20
    assert graph.number_of_nodes() == 17
    assert graph.number_of_edges() > 0

def test_scores_are_bounded(sample):
    scored = score_transactions(sample)
    assert scored.anomaly_score.between(0, 1).all()
    assert set(scored.risk_level) <= {"LOW", "MEDIUM", "HIGH"}

def test_duplicate_ids_rejected(sample):
    bad = pd.concat([sample, sample.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        validate_transactions(bad)

def test_negative_amount_rejected(sample):
    sample.loc[0, "amount"] = -1
    with pytest.raises(ValueError, match="negative"):
        validate_transactions(sample)

def test_network_summary(sample):
    result = network_summary(sample)
    assert result["accounts"] > 0
    assert result["connected_groups"] >= 1
