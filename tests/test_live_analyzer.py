"""Tests for real CSV ingestion, PaySim mapping, safe live SQL console, and live analyzer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fraudgraph import api
from fraudgraph.analyzer import (
    analyze_dataset_live,
    build_default_warehouse_csv,
    compute_benford_analysis,
    compute_psi_drift,
    ingest_csv_to_dataset,
)
from fraudgraph.database import connect, execute_safe_sql, explain_safe_sql, init_schema, load_dataset
from fraudgraph.scoring import TransactionScoreRequest
import numpy as np


class TestRealAnalyzerAndSQL(unittest.TestCase):
    def test_paysim_format_ingestion_and_unlabeled_cycle_detection(self) -> None:
        # Real PaySim-style header with a planted 3-hop circular wire loop + normal background rows
        rows = [
            "step,type,amount,nameOrig,nameDest,isFraud",
            "1,TRANSFER,8500,C100,C200,0",
            "2,TRANSFER,8400,C200,C300,0",
            "3,TRANSFER,8300,C300,C100,0",
            "1,PAYMENT,45,C901,M501,0",
            "2,PAYMENT,62,C902,M502,0",
            "3,PAYMENT,80,C903,M503,0",
            "4,CASH_OUT,9100,C400,C500,0",
            "5,PAYMENT,35,C904,M504,0",
        ]
        ds, meta = ingest_csv_to_dataset("\n".join(rows))
        self.assertEqual(meta["mapping_used"]["src_account_id"], "nameOrig")
        self.assertEqual(meta["mapping_used"]["dst_account_id"], "nameDest")
        self.assertEqual(meta["mapping_used"]["amount"], "amount")
        # PaySim M-prefixed destinations routed into merchants table
        self.assertGreaterEqual(len(ds.merchants), 4)

        result = analyze_dataset_live(ds, meta, reporting_threshold=10000.0)
        self.assertEqual(result["summary"]["dfs_directed_cycles"], 1)
        top_ids = {a["account_id"] for a in result["alerts"][:3]}
        self.assertEqual(top_ids, {"C100", "C200", "C300"})

    def test_live_api_analyze_and_safe_sql_blocking(self) -> None:
        csv_text = build_default_warehouse_csv()
        res = api.analyze_csv(api.AnalyzeRequest(csv_text=csv_text, reporting_threshold=10000.0))
        self.assertEqual(res["mode"], "supervised_and_graph")
        self.assertIn("Hybrid Ensemble", res["models"])
        self.assertGreater(res["models"]["Hybrid Ensemble"]["roc_auc"], 0.80)
        self.assertGreater(len(res["rings"]), 0)

        ds_id = res["dataset_id"]
        sql_ok = api.run_live_sql(
            api.LiveSQLRequest(
                query="SELECT account_id, risk_score FROM v_alert_queue ORDER BY risk_score DESC LIMIT 5",
                dataset_id=ds_id,
            )
        )
        self.assertEqual(sql_ok["row_count"], 5)

        schema = api.get_schema(dataset_id=ds_id)
        obj_names = {o["name"] for o in schema["objects"]}
        self.assertIn("transactions", obj_names)
        self.assertIn("v_alert_queue", obj_names)

        # Ensure destructive or multi-statement SQL is strictly rejected
        conn = connect(":memory:")
        try:
            init_schema(conn)
            for bad in (
                "DROP TABLE transactions",
                "DELETE FROM accounts",
                "SELECT * FROM accounts; DROP TABLE accounts",
                "INSERT INTO devices VALUES ('x','y','z','US',0,0)",
                "PRAGMA writable_schema = ON",
            ):
                with self.assertRaises(ValueError, msg=f"Should have blocked SQL: {bad}"):
                    execute_safe_sql(conn, bad)
        finally:
            conn.close()

    def test_benford_forensics_batch_scoring_explain_and_triage(self) -> None:
        # Log-uniform spans match Benford's Law; uniform [8000, 9900] violates it dramatically!
        rng = np.random.default_rng(123)
        benford_vals = 10.0 ** rng.uniform(1.0, 5.0, size=2000)
        b_good = compute_benford_analysis(benford_vals)
        self.assertLess(b_good["mad"], 0.015)

        fake_vals = rng.uniform(8000.0, 9900.0, size=500)
        b_bad = compute_benford_analysis(fake_vals)
        self.assertEqual(b_bad["conformity"], "nonconformity_suspicious")
        self.assertGreater(b_bad["mad"], 0.05)

        # Batch scoring API
        batch = api.score_batch(
            api.BatchScoreRequest(
                events=[
                    TransactionScoreRequest(amount=45.0, tx_type="card", hour_of_day=13),
                    TransactionScoreRequest(
                        amount=9200.0, tx_type="cashout", hour_of_day=2, is_international=True,
                        in_directed_cycle=True, device_is_emulator=True, device_shared_accounts=5, neighbor_avg_risk=0.85,
                    ),
                ]
            )
        )
        self.assertEqual(batch["count"], 2)
        self.assertEqual(batch["tier_counts"]["LOW"], 1)
        self.assertEqual(batch["tier_counts"]["CRITICAL"], 1)

        # Upload CSV + forensics + EXPLAIN QUERY PLAN + triage CRUD
        csv_text = build_default_warehouse_csv()
        res = api.analyze_csv(api.AnalyzeRequest(csv_text=csv_text, reporting_threshold=10000.0))
        ds_id = res["dataset_id"]
        self.assertIn("benford", res["forensics"])
        self.assertIn("cycles", res)
        self.assertGreater(len(res["forensics"]["daily_timeline"]), 0)

        plan = api.explain_live_sql(
            api.LiveSQLRequest(query="SELECT * FROM transactions WHERE src_account_id = 'ACC_00001'", dataset_id=ds_id)
        )
        self.assertGreater(len(plan["plan"]), 0)

        saved = api.save_triage_decision(
            api.TriageDecisionRequest(account_id=res["alerts"][0]["account_id"], status="ESCALATED_SAR", note="Cycle verified", dataset_id=ds_id)
        )
        self.assertEqual(saved["status"], "ESCALATED_SAR")
        fetched = api.list_triage_decisions(dataset_id=ds_id)
        self.assertEqual(fetched["decisions"][res["alerts"][0]["account_id"]]["status"], "ESCALATED_SAR")

        forensics = api.get_forensics(dataset_id=ds_id)
        self.assertIn("digits", forensics["benford"])
        self.assertEqual(len(forensics["benford"]["digits"]), 9)

        # Ensure explain_safe_sql rejects write statements too
        conn = connect(":memory:")
        try:
            init_schema(conn)
            with self.assertRaises(ValueError):
                explain_safe_sql(conn, "DELETE FROM accounts")
        finally:
            conn.close()

        # PSI drift detection: same distribution = stable; shifted distribution = significant drift
        same_d = compute_psi_drift(rng.lognormal(6, 1, 500), rng.lognormal(6, 1, 500))
        self.assertEqual(same_d["status"], "stable")
        shift_d = compute_psi_drift(rng.lognormal(5, 0.5, 500), rng.lognormal(8.5, 0.5, 500))
        self.assertEqual(shift_d["status"], "significant_drift")


if __name__ == "__main__":
    unittest.main()
