"""End-to-end FraudGraph AI v2.0 orchestration pipeline.

Runs:
  1. Synthetic multi-typology dataset generation -> CSV export -> SQLite warehouse
  2. Point-in-time SQL feature extraction & named analytical SQL typology queries
  3. Sparse multi-layer graph construction, cycle detection, topological metrics & PPMI embeddings
  4. Zero-leakage temporal training (days 0..train_cutoff-1) & unseen future ring evaluation (days train_cutoff..sim_days-1)
  5. Feature-set ablation study, 95% stratified bootstrap CIs, 3-seed GraphSAGE-3x ensemble & risk diffusion
  6. Coordinated ring isolation (Fiedler spectral bisection), SAR packet export, SQLite persistence
  7. High-resolution static figures & multi-tab interactive Investigator Web Console (+ GitHub Pages bundle)
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

from fraudgraph.config import load_config, resolve_repo_path
from fraudgraph.data_generator import generate_dataset, save_dataset_csv
from fraudgraph.database import (
    compute_sql_typology_scores,
    connect,
    extract_sql_features,
    init_schema,
    load_dataset,
    parse_named_queries,
    run_typology_queries,
    save_alerts_and_run,
)
from fraudgraph.evaluation import (
    compute_curves,
    compute_ring_detection_rate,
    compute_typology_breakdown,
    evaluate_binary,
)
from fraudgraph.graph_engine import (
    build_financial_graph,
    detect_coordinated_rings,
    extract_graph_features,
)
from fraudgraph.models import (
    GraphSAGEEnsemble,
    UnsupervisedGraphAnomalyDetector,
    fit_gbdt,
    fit_tabular_logreg,
    graph_risk_diffusion,
)
from fraudgraph.visualize import (
    plot_fraud_network_overview,
    plot_model_comparison,
    plot_ring_case_study,
    plot_temporal_burst_patterns,
    plot_typology_and_features,
)
from fraudgraph.web_console import generate_web_console

EXCLUDED_SQL_COLS = {
    "account_id",
    "ground_truth_fraud",
    "ground_truth_ring_id",
    "ground_truth_typology",
    "active_window",
}


def _cutoff_iso(start_date: str, days: int) -> str:
    base = datetime.fromisoformat(start_date.replace("Z", "+00:00")).astimezone(timezone.utc)
    return (base + timedelta(days=int(days))).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_snapshot(
    conn: Any,
    dataset: Any,
    cfg: dict[str, Any],
    max_day: int,
    cutoff_ts: str,
) -> dict[str, Any]:
    dcfg = cfg["data"]
    gcfg = cfg["graph"]
    seed = int(cfg["project"]["seed"])

    sql_df = extract_sql_features(
        conn=conn,
        max_day=max_day,
        cutoff_ts=cutoff_ts,
        reporting_threshold=float(dcfg["reporting_threshold"]),
        struct_low=float(dcfg["structuring_low"]),
        struct_high=float(dcfg["structuring_high"]),
    )
    typology_dfs = run_typology_queries(
        conn=conn,
        max_day=max_day,
        cutoff_ts=cutoff_ts,
        reporting_threshold=float(dcfg["reporting_threshold"]),
        struct_low=float(dcfg["structuring_low"]),
        struct_high=float(dcfg["structuring_high"]),
    )
    account_ids = sql_df["account_id"].tolist()
    typ_score_df = compute_sql_typology_scores(account_ids, typology_dfs, dataset.transactions, max_day=max_day)

    graph = build_financial_graph(
        account_ids=account_ids,
        transactions_df=dataset.transactions,
        account_device_links_df=dataset.account_device_links,
        devices_df=dataset.devices,
        max_day=max_day,
        cutoff_ts=cutoff_ts,
        infra_edge_weight=float(gcfg["infra_edge_weight"]),
        max_cycle_length=int(gcfg["max_cycle_length"]),
        max_cycles_per_start=int(gcfg["max_cycles_per_start"]),
    )
    graph_df, embeddings = extract_graph_features(
        graph=graph,
        sql_df=sql_df,
        damping=float(gcfg["pagerank_damping"]),
        max_iter=int(gcfg["pagerank_max_iter"]),
        tol=float(gcfg["pagerank_tol"]),
        embedding_dim=int(gcfg["embedding_dim"]),
        ppmi_window=int(gcfg["ppmi_window"]),
        seed=seed,
    )

    merged = sql_df.merge(typ_score_df, on="account_id").merge(graph_df, on="account_id")
    sql_cols = [c for c in sql_df.columns if c not in EXCLUDED_SQL_COLS]
    sql_typ_cols = [c for c in typ_score_df.columns if c != "account_id"]
    graph_cols = [c for c in graph_df.columns if c != "account_id"]
    emb_cols = [f"ppmi_emb_{i}" for i in range(embeddings.shape[1])]

    x_sql = merged[sql_cols].fillna(0.0).to_numpy(dtype=np.float64)
    x_sql_typ = merged[sql_cols + sql_typ_cols].fillna(0.0).to_numpy(dtype=np.float64)
    x_sql_topo = merged[sql_cols + sql_typ_cols + graph_cols].fillna(0.0).to_numpy(dtype=np.float64)
    x_graph_full = np.hstack([x_sql_topo, embeddings.astype(np.float64)])

    return {
        "df": merged,
        "graph": graph,
        "typology_dfs": typology_dfs,
        "sql_cols": sql_cols,
        "full_cols": sql_cols + sql_typ_cols + graph_cols + emb_cols,
        "x_sql": x_sql,
        "x_sql_typ": x_sql_typ,
        "x_sql_topo": x_sql_topo,
        "x_full": x_graph_full,
        "embeddings": embeddings,
    }


def _assign_reason_codes(row: pd.Series) -> list[str]:
    codes: list[str] = []
    if row["graph_cycle_count"] > 0 or row["sql_cycle_hits"] > 0:
        codes.append("CIRCULAR_CYCLE_DETECTED")
    if row["sql_smurf_hit"] > 0 or row["out_structuring_count"] + row["in_structuring_count"] >= 3:
        codes.append("STRUCTURING_BELOW_THRESHOLD")
    if row["sql_mule_hub_hit"] > 0 or (row["unique_in_accounts"] >= 4 and 0.72 <= row["pass_through_ratio"] <= 1.25):
        codes.append("RAPID_PASS_THROUGH_MULE")
    if row["sql_emulator_cluster_hit"] > 0 or row["shares_emulator_cluster"] > 0:
        codes.append("SHARED_EMULATOR_CLUSTER")
    if row["sql_collusive_merchant_hit"] > 0 or row["refund_to_card_amt_ratio"] >= 0.45:
        codes.append("COLLUSIVE_REFUND_CYCLING")
    if row["sql_bustout_hit"] > 0 or (row["max_dormancy_gap_hours"] >= 144 and row["max_24h_credit_util"] >= 0.45):
        codes.append("DORMANT_BUST_OUT_SPIKE")
    if row["graphsage_prob"] >= 0.65:
        codes.append("HIGH_GNN_RISK_NEIGHBORHOOD")
    if row["unsupervised_score"] >= 0.68:
        codes.append("ANOMALOUS_GRAPH_TOPOLOGY")
    if row["night_tx_ratio"] >= 0.40 and row["intl_tx_ratio"] >= 0.30:
        codes.append("NIGHT_INTL_VELOCITY")
    return codes or ["ELEVATED_BEHAVIORAL_SCORE"]


def _risk_tier(score: float, tiers: dict[str, float]) -> str:
    if score >= float(tiers["critical"]):
        return "CRITICAL"
    if score >= float(tiers["high"]):
        return "HIGH"
    if score >= float(tiers["medium"]):
        return "MEDIUM"
    return "LOW"


def _write_sar_exports(
    detected_rings: list[dict[str, Any]],
    alerts_df: pd.DataFrame,
    metrics_payload: dict[str, Any],
    reports_dir: Path,
    max_packets: int,
) -> None:
    alert_map = alerts_df.set_index("account_id").to_dict(orient="index")
    packets: list[dict[str, Any]] = []
    md_lines = [
        "# FraudGraph AI v2.0 — Suspicious Activity Report (SAR) Case Summary",
        "",
        f"Generated: `{metrics_payload['generated_at']}`",
        "",
        f"- **Accounts Analyzed:** {metrics_payload['dataset_summary']['num_accounts']:,}",
        f"- **Transactions Analyzed:** {metrics_payload['dataset_summary']['num_transactions']:,}",
        f"- **Coordinated Rings Surfaced:** {metrics_payload['ring_detection']['detected_rings']}/{metrics_payload['ring_detection']['total_rings']} ({metrics_payload['ring_detection']['overall_ring_detection_rate']*100:.1f}%)",
        f"- **Unseen Test Rings Detected:** {metrics_payload['ring_detection']['test_detected_rings']}/{metrics_payload['ring_detection']['test_rings']} ({metrics_payload['ring_detection']['test_ring_detection_rate']*100:.1f}%)",
        f"- **Hybrid Test PR-AUC:** {metrics_payload['models']['FraudGraph Hybrid Ensemble']['pr_auc']:.4f}",
        "",
        "## Priority Investigated Rings",
        "",
    ]

    for ring in detected_rings[:max_packets]:
        members_info = []
        for aid in ring["member_accounts"]:
            info = alert_map.get(aid, {})
            members_info.append(
                {
                    "account_id": aid,
                    "risk_score": round(float(info.get("risk_score", 0.0)), 2),
                    "risk_tier": info.get("risk_tier", "LOW"),
                    "primary_signal": info.get("primary_signal", "N/A"),
                    "reason_codes": json.loads(info.get("reason_codes_json", "[]")),
                }
            )
        members_info.sort(key=lambda x: x["risk_score"], reverse=True)
        top_reasons: dict[str, int] = {}
        for m in members_info:
            for r in m["reason_codes"]:
                top_reasons[r] = top_reasons.get(r, 0) + 1
        dominant_reasons = [k for k, _ in sorted(top_reasons.items(), key=lambda x: -x[1])[:4]]

        pkt = {
            "ring_id": ring["detected_ring_id"],
            "member_count": ring["size"],
            "avg_risk_score": ring["avg_risk_score"],
            "max_risk_score": ring["max_risk_score"],
            "internal_tx_edges": ring["internal_tx_edges"],
            "internal_infra_edges": ring["internal_infra_edges"],
            "internal_volume_usd": ring["internal_volume_usd"],
            "density": ring["density"],
            "dominant_reason_codes": dominant_reasons,
            "members": members_info,
        }
        packets.append(pkt)
        top_accounts = ", ".join(
            f"`{member['account_id']}` ({member['risk_score']:.1f})"
            for member in members_info[:5]
        )
        md_lines.extend(
            [
                f"### {pkt['ring_id']} — {pkt['member_count']} Accounts | Max Risk {pkt['max_risk_score']:.1f}/100 | Internal Volume ${pkt['internal_volume_usd']:,.2f}",
                f"- **Edges:** {pkt['internal_tx_edges']} transaction edges, {pkt['internal_infra_edges']} shared-device/IP links (density `{pkt['density']:.3f}`)",
                f"- **Primary Indicators:** {', '.join(f'`{c}`' for c in dominant_reasons)}",
                f"- **Top Accounts:** {top_accounts}",
                "",
            ]
        )

    (reports_dir / "sar_packets.json").write_text(json.dumps(packets, indent=2), encoding="utf-8")
    (reports_dir / "sar_summary.md").write_text("\n".join(md_lines), encoding="utf-8")


def run_pipeline(config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute the complete FraudGraph AI v2.0 pipeline and return metrics summary."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    dcfg = cfg["data"]
    mcfg = cfg["models"]
    ocfg = cfg["outputs"]

    train_cutoff = int(cfg["split"]["train_day_cutoff"])
    sim_days = int(dcfg["simulation_days"])
    start_date = str(dcfg["start_date"])
    top_k_values = [int(k) for k in ocfg["top_k_values"]]
    n_boot = int(ocfg.get("bootstrap_samples", 250))

    db_path = resolve_repo_path(dcfg["db_path"])
    export_dir = resolve_repo_path(dcfg["export_dir"])
    reports_dir = resolve_repo_path(ocfg["reports_dir"])
    figures_dir = resolve_repo_path(ocfg["figures_dir"])
    site_dir = resolve_repo_path(ocfg.get("site_dir", "site"))
    artifacts_dir = resolve_repo_path("artifacts")
    for p in (reports_dir, figures_dir, site_dir, artifacts_dir):
        p.mkdir(parents=True, exist_ok=True)

    dataset = generate_dataset(cfg)
    save_dataset_csv(dataset, export_dir)

    conn = connect(db_path)
    try:
        init_schema(conn)
        load_dataset(conn, dataset)

        train_snap = _build_snapshot(conn, dataset, cfg, max_day=train_cutoff, cutoff_ts=_cutoff_iso(start_date, train_cutoff))
        full_snap = _build_snapshot(conn, dataset, cfg, max_day=sim_days, cutoff_ts=_cutoff_iso(start_date, sim_days))

        obs_fraud_train_ids = set(
            dataset.transactions[(dataset.transactions["day_index"] < train_cutoff) & (dataset.transactions["is_fraud_tx"] == 1)]["src_account_id"].unique()
        ) | set(
            dataset.transactions[(dataset.transactions["day_index"] < train_cutoff) & (dataset.transactions["is_fraud_tx"] == 1) & (dataset.transactions["dst_account_id"].notna())]["dst_account_id"].unique()
        )
        y_train = train_snap["df"]["account_id"].isin(obs_fraud_train_ids).to_numpy(dtype=int)

        full_df = full_snap["df"]
        eval_mask = (full_df["active_window"] != "train").to_numpy()
        y_test = full_df["ground_truth_fraud"].to_numpy(dtype=int)[eval_mask]

        # Fit models strictly on TRAIN snapshot
        lr_scaler, lr_clf = fit_tabular_logreg(train_snap["x_sql"], y_train, seed=seed)
        p_lr_full = lr_clf.predict_proba(np.clip(lr_scaler.transform(full_snap["x_sql"]), -10.0, 10.0))[:, 1]

        gbdt_sql = fit_gbdt(train_snap["x_sql"], y_train, seed=seed)
        p_gbdt_sql_full = gbdt_sql.predict_proba(full_snap["x_sql"])[:, 1]

        gbdt_sql_typ = fit_gbdt(train_snap["x_sql_typ"], y_train, seed=seed)
        p_gbdt_sql_typ = gbdt_sql_typ.predict_proba(full_snap["x_sql_typ"])[:, 1]

        gbdt_sql_topo = fit_gbdt(train_snap["x_sql_topo"], y_train, seed=seed)
        p_gbdt_sql_topo = gbdt_sql_topo.predict_proba(full_snap["x_sql_topo"])[:, 1]

        unsup_cfg = mcfg["isolation_forest"]
        lof_cfg = mcfg["lof"]
        unsup_det = UnsupervisedGraphAnomalyDetector(
            n_estimators=int(unsup_cfg["n_estimators"]),
            contamination=float(unsup_cfg["contamination"]),
            n_neighbors=int(lof_cfg["n_neighbors"]),
            seed=seed,
        )
        unsup_det.fit(train_snap["x_full"])
        p_unsup_full = unsup_det.score_samples(full_snap["x_full"])

        gbdt_graph = fit_gbdt(train_snap["x_full"], y_train, seed=seed)
        p_gbdt_graph_full = gbdt_graph.predict_proba(full_snap["x_full"])[:, 1]

        sage_scaler = RobustScaler()
        x_tr_sage = np.clip(sage_scaler.fit_transform(train_snap["x_full"]), -6.0, 6.0)
        x_fu_sage = np.clip(sage_scaler.transform(full_snap["x_full"]), -6.0, 6.0)
        scfg = mcfg["graphsage"]
        sage = GraphSAGEEnsemble(
            n_models=int(scfg.get("n_models", 3)),
            in_dim=x_tr_sage.shape[1],
            hidden_dim=int(scfg["hidden_dim"]),
            dropout=float(scfg["dropout"]),
            learning_rate=float(scfg["learning_rate"]),
            weight_decay=float(scfg["weight_decay"]),
            epochs=int(scfg["epochs"]),
            pos_weight_cap=float(scfg["pos_weight_cap"]),
            label_smoothing=float(scfg.get("label_smoothing", 0.02)),
            seed=seed,
        )
        sage.fit(x_tr_sage, train_snap["graph"].adj_norm_sage, y_train)
        p_sage_full = sage.predict_proba(x_fu_sage, full_snap["graph"].adj_norm_sage)

        diff_cfg = mcfg.get("risk_diffusion", {"alpha": 0.25, "steps": 2})
        p_sage_diff = graph_risk_diffusion(
            p_sage_full,
            full_snap["graph"].adj_norm_sage,
            alpha=float(diff_cfg["alpha"]),
            steps=int(diff_cfg["steps"]),
        )

        p_sql_full = full_df["sql_typology_score"].to_numpy(dtype=np.float64)

        ew = mcfg["ensemble_weights"]
        p_hybrid_full = np.clip(
            float(ew["graphsage"]) * p_sage_diff
            + float(ew["gbdt_graph"]) * p_gbdt_graph_full
            + float(ew["unsupervised_graph"]) * p_unsup_full
            + float(ew["sql_typology"]) * p_sql_full,
            0.0,
            1.0,
        )
        risk_scores_100 = p_hybrid_full * 100.0

        # Feature ablation study on unseen temporal test set
        ablation_study = [
            {
                "stage": "SQL Window Features Only",
                "features": int(train_snap["x_sql"].shape[1]),
                "pr_auc": round(float(average_precision_score(y_test, p_gbdt_sql_full[eval_mask])), 4),
                "roc_auc": round(float(roc_auc_score(y_test, p_gbdt_sql_full[eval_mask])), 4),
            },
            {
                "stage": "+ SQL Typology Flags",
                "features": int(train_snap["x_sql_typ"].shape[1]),
                "pr_auc": round(float(average_precision_score(y_test, p_gbdt_sql_typ[eval_mask])), 4),
                "roc_auc": round(float(roc_auc_score(y_test, p_gbdt_sql_typ[eval_mask])), 4),
            },
            {
                "stage": "+ Graph Topology & Cycles",
                "features": int(train_snap["x_sql_topo"].shape[1]),
                "pr_auc": round(float(average_precision_score(y_test, p_gbdt_sql_topo[eval_mask])), 4),
                "roc_auc": round(float(roc_auc_score(y_test, p_gbdt_sql_topo[eval_mask])), 4),
            },
            {
                "stage": "+ PPMI Spectral Embeddings",
                "features": int(train_snap["x_full"].shape[1]),
                "pr_auc": round(float(average_precision_score(y_test, p_gbdt_graph_full[eval_mask])), 4),
                "roc_auc": round(float(roc_auc_score(y_test, p_gbdt_graph_full[eval_mask])), 4),
            },
            {
                "stage": "+ GraphSAGE-3x + Diffusion Ensemble",
                "features": int(train_snap["x_full"].shape[1]),
                "pr_auc": round(float(average_precision_score(y_test, p_hybrid_full[eval_mask])), 4),
                "roc_auc": round(float(roc_auc_score(y_test, p_hybrid_full[eval_mask])), 4),
            },
        ]

        scored_models = {
            "SQL Rules Only": p_sql_full,
            "Tabular LogReg (SQL)": p_lr_full,
            "Tabular GBDT (SQL)": p_gbdt_sql_full,
            "Unsupervised Graph Anomaly": p_unsup_full,
            "GraphSAGE-3x GNN (NumPy)": p_sage_full,
            "GraphSAGE+Diff (NumPy)": p_sage_diff,
            "Graph GBDT (SQL+Graph)": p_gbdt_graph_full,
            "FraudGraph Hybrid Ensemble": p_hybrid_full,
        }
        model_metrics: dict[str, dict[str, Any]] = {}
        model_curves: dict[str, dict[str, list[float]]] = {}
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        run_records: list[dict[str, Any]] = []
        for name, scores_all in scored_models.items():
            scores_eval = scores_all[eval_mask]
            m = evaluate_binary(
                y_test,
                scores_eval,
                threshold=float(scfg["threshold"]),
                top_k_values=top_k_values,
                bootstrap_samples=n_boot,
                seed=seed,
            )
            model_metrics[name] = m
            model_curves[name] = compute_curves(y_test, scores_eval)
            run_records.append(
                {
                    "run_id": f"RUN_{uuid.uuid4().hex[:10].upper()}",
                    "created_at": now_iso,
                    "model_name": name,
                    "split_name": f"temporal_test_days_{train_cutoff}_{sim_days - 1}",
                    "roc_auc": m["roc_auc"],
                    "pr_auc": m["pr_auc"],
                    "f1_score": m["f1"],
                    "precision_at_50": m.get("precision_at_50", 0.0),
                    "recall_at_50": m.get("recall_at_50", 0.0),
                    "params_json": json.dumps({"seed": seed, "train_cutoff": train_cutoff, "version": "2.0"}),
                }
            )

        perm = permutation_importance(
            gbdt_graph,
            full_snap["x_full"][eval_mask],
            y_test,
            n_repeats=5,
            random_state=seed,
            scoring="average_precision",
        )
        feat_imp = sorted(
            [(full_snap["full_cols"][i], max(0.0, float(perm.importances_mean[i]))) for i in range(len(full_snap["full_cols"]))],
            key=lambda x: -x[1],
        )

        tiers = mcfg["alert_tiers"]
        ring_assign, detected_rings = detect_coordinated_rings(
            graph=full_snap["graph"],
            risk_scores=risk_scores_100,
            high_risk_threshold=float(tiers["medium"]),
            min_ring_size=int(cfg["graph"]["min_ring_size"]),
        )

        alert_rows = full_df.copy()
        alert_rows["detected_ring_id"] = ring_assign
        alert_rows["graphsage_prob"] = p_sage_diff
        alert_rows["gbdt_prob"] = p_gbdt_graph_full
        alert_rows["unsupervised_score"] = p_unsup_full
        alert_rows["risk_score"] = risk_scores_100

        alerts_records = []
        for idx, row in alert_rows.iterrows():
            score = float(row["risk_score"])
            tier = _risk_tier(score, tiers)
            reasons = _assign_reason_codes(row)
            sig_map = {
                "GraphSAGE_3x": float(row["graphsage_prob"]),
                "GBDT_Graph": float(row["gbdt_prob"]),
                "Unsupervised_Graph": float(row["unsupervised_score"]),
                "SQL_Typology": float(row["sql_typology_score"]),
            }
            primary = max(sig_map, key=sig_map.get)
            alerts_records.append(
                {
                    "alert_id": f"ALT_{idx + 1:05d}",
                    "account_id": str(row["account_id"]),
                    "detected_ring_id": row["detected_ring_id"],
                    "risk_score": round(score, 2),
                    "risk_tier": tier,
                    "graphsage_prob": round(float(row["graphsage_prob"]), 4),
                    "gbdt_prob": round(float(row["gbdt_prob"]), 4),
                    "unsupervised_score": round(float(row["unsupervised_score"]), 4),
                    "sql_typology_score": round(float(row["sql_typology_score"]), 4),
                    "primary_signal": primary,
                    "reason_codes_json": json.dumps(reasons),
                    "total_volume_usd": round(float(row["out_amount_total"] + row["in_amount_total"]), 2),
                    "created_at": now_iso,
                }
            )
        alerts_df = pd.DataFrame(alerts_records).sort_values("risk_score", ascending=False).reset_index(drop=True)
        save_alerts_and_run(conn, alerts_df, run_records)

        typ_breakdown = compute_typology_breakdown(dataset.accounts, risk_scores_100, high_threshold=float(tiers["medium"]))
        ring_detection = compute_ring_detection_rate(dataset.accounts, alerts_df, min_alert_tier="MEDIUM")

        sql_typ_summary = {name: int(len(df)) for name, df in full_snap["typology_dfs"].items()}
        sql_typ_summary["graph_dfs_directed_cycles"] = len(full_snap["graph"].detected_cycles)
        (reports_dir / "sql_typology_summary.json").write_text(json.dumps(sql_typ_summary, indent=2), encoding="utf-8")

        # Build SQL Workbench payload with exact query SQL + preview rows
        named_queries = parse_named_queries()
        sql_workbench: list[dict[str, Any]] = []
        for q_name, q_df in full_snap["typology_dfs"].items():
            sql_workbench.append(
                {
                    "name": q_name,
                    "sql": named_queries.get(q_name, ""),
                    "total_rows": int(len(q_df)),
                    "rows": q_df.head(15).fillna("").to_dict(orient="records"),
                }
            )
        (reports_dir / "sql_workbench.json").write_text(json.dumps(sql_workbench, indent=2), encoding="utf-8")

        metrics_payload: dict[str, Any] = {
            "version": "2.0.0",
            "generated_at": now_iso,
            "seed": seed,
            "dataset_summary": {
                "num_accounts": int(len(dataset.accounts)),
                "num_merchants": int(len(dataset.merchants)),
                "num_devices": int(len(dataset.devices)),
                "num_transactions": int(len(dataset.transactions)),
                "num_fraud_accounts": int(dataset.accounts["ground_truth_fraud"].sum()),
                "num_fraud_transactions": int(dataset.transactions["is_fraud_tx"].sum()),
                "num_ground_truth_rings": int(len(dataset.fraud_rings)),
                "train_observed_fraud_accounts": int(y_train.sum()),
                "test_unseen_fraud_accounts": int(y_test.sum()),
                "test_eval_accounts": int(eval_mask.sum()),
                "detected_candidate_rings": int(len(detected_rings)),
            },
            "sql_typology_hits": sql_typ_summary,
            "models": model_metrics,
            "ablation_study": ablation_study,
            "typology_breakdown": typ_breakdown,
            "ring_detection": {k: v for k, v in ring_detection.items() if k != "rings"},
            "top_features": [{"feature": f, "importance": round(val, 4)} for f, val in feat_imp[:15]],
            "graphsage_loss_start": round(float(sage.loss_history[0]), 4) if sage.loss_history else None,
            "graphsage_loss_end": round(float(sage.loss_history[-1]), 4) if sage.loss_history else None,
        }
        (reports_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
        alerts_df.head(300).to_csv(reports_dir / "alerts.csv", index=False)
        _write_sar_exports(detected_rings, alerts_df, metrics_payload, reports_dir, int(ocfg["max_sar_packets"]))

        joblib.dump(
            {
                "config": cfg,
                "full_cols": full_snap["full_cols"],
                "sql_cols": full_snap["sql_cols"],
                "sage_scaler": sage_scaler,
                "graphsage": sage,
                "gbdt_graph": gbdt_graph,
                "unsup_det": unsup_det,
                "detected_rings": detected_rings,
            },
            artifacts_dir / "model_bundle.joblib",
        )

        plot_fraud_network_overview(full_snap["graph"], dataset.accounts, risk_scores_100, figures_dir / "fraud_network_overview.png", seed=seed)
        plot_model_comparison(model_metrics, model_curves, figures_dir / "model_comparison.png")
        plot_typology_and_features(typ_breakdown, feat_imp, figures_dir / "typology_breakdown.png")
        plot_temporal_burst_patterns(dataset.transactions, train_cutoff, float(dcfg["reporting_threshold"]), figures_dir / "temporal_burst_patterns.png")
        plot_ring_case_study(dataset.accounts, dataset.transactions, alerts_df, figures_dir / "ring_case_study.png")

        generate_web_console(
            graph=full_snap["graph"],
            accounts_df=dataset.accounts,
            alerts_df=alerts_df,
            detected_rings=detected_rings,
            metrics_payload=metrics_payload,
            model_curves=model_curves,
            sql_workbench=sql_workbench,
            output_html=reports_dir / "dashboard.html",
            site_dir=site_dir,
            figures_dir=figures_dir,
            seed=seed,
        )
    finally:
        conn.close()

    return metrics_payload
