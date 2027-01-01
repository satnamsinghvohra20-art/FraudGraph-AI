"""Tests for synthetic network generation, SQLite warehouse, and analytical SQL queries."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fraudgraph.config import load_config
from fraudgraph.data_generator import generate_dataset
from fraudgraph.database import (
    connect,
    extract_sql_features,
    init_schema,
    load_dataset,
    run_typology_queries,
)


def _small_cfg() -> dict:
    cfg = copy.deepcopy(load_config(ROOT / "configs" / "default.yaml"))
    cfg["data"]["num_accounts"] = 450
    cfg["data"]["num_merchants"] = 70
    cfg["data"]["num_devices"] = 340
    cfg["data"]["num_legit_households"] = 25
    cfg["data"]["rings"] = {
        "circular_layering": 2,
        "mule_funnel": 2,
        "shared_infra_cluster": 2,
        "collusive_merchant": 2,
        "bust_out_syndicate": 2,
    }
    return cfg


class TestDataAndSQL(unittest.TestCase):
    def test_generator_deterministic_and_multitypology(self) -> None:
        cfg = _small_cfg()
        d1 = generate_dataset(cfg)
        d2 = generate_dataset(cfg)

        self.assertEqual(len(d1.transactions), len(d2.transactions))
        self.assertEqual(
            d1.accounts["ground_truth_fraud"].sum(),
            d2.accounts["ground_truth_fraud"].sum(),
        )
        typologies = set(d1.fraud_rings["typology"].unique())
        expected = {
            "circular_layering",
            "mule_funnel",
            "shared_infra_cluster",
            "collusive_merchant",
            "bust_out_syndicate",
        }
        self.assertEqual(typologies, expected)
        # Ensure both train and unseen test windows exist for inductive evaluation
        windows = set(d1.fraud_rings["window"].unique())
        self.assertEqual(windows, {"train", "test"})

    def test_sql_schema_features_and_typologies(self) -> None:
        cfg = _small_cfg()
        dataset = generate_dataset(cfg)
        conn = connect(":memory:")
        try:
            init_schema(conn)
            load_dataset(conn, dataset)

            # Train-window SQL feature extraction strictly excludes future days
            feat_tr = extract_sql_features(
                conn=conn,
                max_day=20,
                cutoff_ts="2026-10-21T00:00:00Z",
                reporting_threshold=10000.0,
                struct_low=7500.0,
                struct_high=9950.0,
            )
            self.assertEqual(len(feat_tr), len(dataset.accounts))
            self.assertFalse(feat_tr["out_tx_count"].isna().any())
            self.assertFalse(feat_tr["pass_through_ratio"].isna().any())

            # Full-window analytical SQL typology queries execute cleanly and detect planted patterns
            typ_res = run_typology_queries(
                conn=conn,
                max_day=30,
                cutoff_ts="2026-10-31T00:00:00Z",
                reporting_threshold=10000.0,
                struct_low=7500.0,
                struct_high=9950.0,
            )
            for name in (
                "circular_layering_cycles",
                "smurfing_structuring",
                "mule_funnel_hubs",
                "shared_device_rings",
                "collusive_merchants",
                "bust_out_reactivation",
            ):
                self.assertIn(name, typ_res)
                self.assertGreater(len(typ_res[name]), 0, f"Expected SQL typology '{name}' to surface hits")
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
