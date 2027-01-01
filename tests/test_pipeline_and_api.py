"""Integration tests for full FraudGraph pipeline and FastAPI handlers."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fraudgraph import api
from fraudgraph.config import load_config
from fraudgraph.pipeline import run_pipeline


class TestPipelineAndAPI(unittest.TestCase):
    def test_end_to_end_pipeline_and_api_handlers(self) -> None:
        cfg = load_config(ROOT / "configs" / "default.yaml")
        cfg["data"]["num_accounts"] = 480
        cfg["data"]["num_merchants"] = 80
        cfg["data"]["num_devices"] = 360
        cfg["data"]["num_legit_households"] = 25
        cfg["data"]["rings"] = {
            "circular_layering": 2,
            "mule_funnel": 2,
            "shared_infra_cluster": 2,
            "collusive_merchant": 2,
            "bust_out_syndicate": 2,
        }
        cfg["models"]["graphsage"]["epochs"] = 50
        cfg["models"]["isolation_forest"]["n_estimators"] = 80

        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                cfg_path = Path(tmpdir) / "smoke.yaml"
                cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

                # Point API config resolution to smoke config via configs/default.yaml
                (Path(tmpdir) / "configs").mkdir(exist_ok=True)
                (Path(tmpdir) / "configs" / "default.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

                metrics = run_pipeline(cfg_path)
                hybrid = metrics["models"]["FraudGraph Hybrid Ensemble"]
                self.assertGreater(hybrid["roc_auc"], 0.80)
                self.assertGreater(hybrid["pr_auc"], 0.60)
                self.assertGreaterEqual(metrics["ring_detection"]["overall_ring_detection_rate"], 0.70)

                # Confirm key generated files exist
                for rel in (
                    "data/fraudgraph.db",
                    "reports/metrics.json",
                    "reports/alerts.csv",
                    "reports/sar_packets.json",
                    "reports/sar_summary.md",
                    "reports/dashboard.html",
                    "docs/images/fraud_network_overview.png",
                    "docs/images/model_comparison.png",
                    "docs/images/typology_breakdown.png",
                    "docs/images/temporal_burst_patterns.png",
                    "docs/images/ring_case_study.png",
                ):
                    self.assertTrue((Path(tmpdir) / rel).exists(), f"Missing output: {rel}")

                # Verify FastAPI endpoint handlers directly (no httpx dependency needed)
                health = api.health()
                self.assertEqual(health["status"], "ok")
                self.assertTrue(health["database_ready"])
                alerts = api.get_alerts(tier=None, ring_id=None, limit=10)
                self.assertEqual(len(alerts), 10)
                detail = api.get_account_detail(alerts[0]["account_id"])
                self.assertIn("recent_transactions", detail)
                rings = api.get_rings()
                self.assertGreater(len(rings), 0)
                typ = api.get_typology_query("smurfing_structuring", limit=10)
                self.assertEqual(typ["typology"], "smurfing_structuring")
            finally:
                os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()
