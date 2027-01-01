"""Command-line interface for FraudGraph AI."""

from __future__ import annotations

import argparse
import json
import sys

from fraudgraph.config import load_config, resolve_repo_path
from fraudgraph.database import connect, parse_named_queries
from fraudgraph.pipeline import run_pipeline


def _print_summary(metrics: dict) -> None:
    ds = metrics["dataset_summary"]
    rd = metrics["ring_detection"]
    print("\n=== FraudGraph AI Pipeline Summary ===")
    print(f"Accounts: {ds['num_accounts']:,} | Transactions: {ds['num_transactions']:,} | Fraud Rings: {ds['num_ground_truth_rings']}")
    print(f"Train Observed Fraud Accounts: {ds['train_observed_fraud_accounts']} | Unseen Test Fraud Accounts: {ds['test_unseen_fraud_accounts']}")
    print(f"Overall Rings Detected: {rd['detected_rings']}/{rd['total_rings']} ({rd['overall_ring_detection_rate'] * 100:.1f}%)")
    print(f"Unseen Test Rings Detected: {rd['test_detected_rings']}/{rd['test_rings']} ({rd['test_ring_detection_rate'] * 100:.1f}%)")
    print("\n--- Unseen Temporal Test Benchmark ---")
    print(f"{'Model':<29} {'ROC-AUC':>8} {'PR-AUC':>8} {'F1':>7} {'R@50':>7} {'P@50':>7}")
    for name, m in metrics["models"].items():
        print(
            f"{name:<29} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f} {m['f1']:>7.4f} "
            f"{m.get('recall_at_50', 0.0):>7.4f} {m.get('precision_at_50', 0.0):>7.4f}"
        )
    print("\nSQL Typology Query Hits:", json.dumps(metrics["sql_typology_hits"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fraudgraph", description="FraudGraph AI coordinated financial fraud detector")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Generate dataset, run SQL+Graph+GraphSAGE pipeline, reports, and figures")
    p_run.add_argument("--config", default="configs/default.yaml", help="Path to YAML config file")

    p_sql = sub.add_parser("sql-report", help="Run a named SQL typology query against the built SQLite warehouse")
    p_sql.add_argument("--query", default="sar_queue_summary", help="Query name from sql/typologies.sql")
    p_sql.add_argument("--limit", type=int, default=15)
    p_sql.add_argument("--config", default="configs/default.yaml")

    p_serve = sub.add_parser("serve", help="Run the FastAPI service (requires optional uvicorn dependency)")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command == "run":
        metrics = run_pipeline(args.config)
        _print_summary(metrics)
        return 0

    if args.command == "sql-report":
        cfg = load_config(args.config)
        db_path = resolve_repo_path(cfg["data"]["db_path"])
        if not db_path.exists():
            print("Database not found. Run `python -m fraudgraph run` first.", file=sys.stderr)
            return 1
        queries = parse_named_queries()
        if args.query not in queries:
            print(f"Unknown query '{args.query}'. Choose from: {', '.join(queries.keys())}", file=sys.stderr)
            return 1
        conn = connect(db_path)
        try:
            params = {
                "max_day": int(cfg["data"]["simulation_days"]),
                "cutoff_ts": "2099-01-01T00:00:00Z",
                "reporting_threshold": float(cfg["data"]["reporting_threshold"]),
                "struct_low": float(cfg["data"]["structuring_low"]),
                "struct_high": float(cfg["data"]["structuring_high"]),
            }
            rows = conn.execute(queries[args.query], params).fetchmany(args.limit)
            print(json.dumps([dict(r) for r in rows], indent=2))
        finally:
            conn.close()
        return 0

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            print("uvicorn is not installed. Run `pip install 'fraudgraph-ai[api]'` to launch the HTTP server.", file=sys.stderr)
            return 1
        uvicorn.run("fraudgraph.api:app", host=args.host, port=args.port, reload=False)
        return 0

    return 1
