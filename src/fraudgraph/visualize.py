"""Publication-quality static figures and self-contained interactive HTML network dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from fraudgraph.graph_engine import FinancialGraph

# Cohesive dark-slate analytical palette
BG_DARK = "#0f172a"
PANEL_DARK = "#1e293b"
GRID_COLOR = "#334155"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"

TYPOLOGY_COLORS = {
    "normal": "#475569",
    "circular_layering": "#f43f5e",
    "mule_funnel": "#f59e0b",
    "shared_infra_cluster": "#a855f7",
    "collusive_merchant": "#06b6d4",
    "bust_out_syndicate": "#22c55e",
}

TYPOLOGY_LABELS = {
    "normal": "Normal",
    "circular_layering": "Circular Layering",
    "mule_funnel": "Mule Funnel / Smurfing",
    "shared_infra_cluster": "Shared-Infra Cluster",
    "collusive_merchant": "Collusive Merchant",
    "bust_out_syndicate": "Bust-Out Syndicate",
}


def _apply_dark_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": PANEL_DARK,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_LIGHT,
            "text.color": TEXT_LIGHT,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.45,
            "legend.facecolor": PANEL_DARK,
            "legend.edgecolor": GRID_COLOR,
            "font.family": "DejaVu Sans",
            "savefig.facecolor": BG_DARK,
        }
    )


def _spring_layout(
    adj_undir: np.ndarray,
    seed: int = 42,
    iterations: int = 120,
    k_scale: float = 1.0,
) -> np.ndarray:
    """Fast vectorized Fruchterman-Reingold spring layout with center-gravity damping."""
    n = adj_undir.shape[0]
    if n == 0:
        return np.zeros((0, 2))
    if n == 1:
        return np.zeros((1, 2))
    rng = np.random.default_rng(seed)
    pos = rng.normal(0.0, 0.85, size=(n, 2))
    k = k_scale * np.sqrt(1.0 / max(n, 1))
    adj_bin = (adj_undir > 0).astype(np.float64)
    temp = 0.9

    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt(np.sum(delta * delta, axis=2) + 1e-6)
        np.fill_diagonal(dist, 1e6)

        rep_mag = (k * k) / dist
        disp = np.sum(delta * (rep_mag / dist)[:, :, None], axis=1)

        att_mag = (dist * dist / k) * adj_bin
        disp -= np.sum(delta * (att_mag / dist)[:, :, None], axis=1)

        # Gentle gravity prevents isolated components from crushing the main cluster
        disp -= 0.14 * pos

        dlen = np.sqrt(np.sum(disp * disp, axis=1, keepdims=True) + 1e-8)
        step_size = np.minimum(dlen, temp)
        pos += (disp / dlen) * step_size
        temp *= 0.965

    pos -= pos.mean(axis=0, keepdims=True)
    max_abs = np.max(np.abs(pos)) + 1e-8
    return pos / max_abs


def _ring_grid_layout(
    accounts_df: pd.DataFrame,
    selected: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Arrange coordinated fraud rings cleanly in a gallery grid with internal circular/hub geometry."""
    rng = np.random.default_rng(seed)
    m = len(selected)
    pos = np.zeros((m, 2), dtype=np.float64)

    rings_map: dict[str, list[int]] = {}
    normals: list[int] = []
    for local_i, g_i in enumerate(selected):
        rid = accounts_df.iloc[int(g_i)]["ground_truth_ring_id"]
        if pd.notna(rid):
            rings_map.setdefault(str(rid), []).append(local_i)
        else:
            normals.append(local_i)

    # Order rings by typology so same colors sit harmoniously together
    ordered_rings = sorted(
        rings_map.items(),
        key=lambda kv: (str(accounts_df.iloc[int(selected[kv[1][0]])]["ground_truth_typology"]), kv[0]),
    )
    n_rings = max(len(ordered_rings), 1)
    cols = 6
    rows = int(np.ceil(n_rings / cols))
    cell_x = 2.6
    cell_y = 2.5

    for idx, (_, members) in enumerate(ordered_rings):
        r = idx // cols
        c = idx % cols
        cx = (c - (cols - 1) / 2.0) * cell_x
        cy = ((rows - 1) / 2.0 - r) * cell_y
        k = len(members)
        angles = np.linspace(0, 2 * np.pi, k, endpoint=False) + rng.uniform(0, 0.3)
        rad = 0.72 if k <= 6 else 0.85
        for li, ang in zip(members, angles):
            pos[li] = [cx + rad * np.cos(ang), cy + rad * np.sin(ang)]

    # Place sampled normal context nodes softly in the outer border halo
    if normals:
        x_span = (cols / 2.0) * cell_x + 0.9
        y_span = (rows / 2.0) * cell_y + 0.8
        n_angles = np.linspace(0, 2 * np.pi, len(normals), endpoint=False)
        for li, ang in zip(normals, n_angles):
            jitter = rng.uniform(0.88, 1.08)
            pos[li] = [x_span * jitter * np.cos(ang), y_span * jitter * np.sin(ang)]

    return pos


def plot_fraud_network_overview(
    graph: FinancialGraph,
    accounts_df: pd.DataFrame,
    risk_scores: np.ndarray,
    output_path: Path,
    seed: int = 42,
) -> None:
    """Plot all 22 coordinated fraud rings clearly in a structured topology view plus normal context."""
    _apply_dark_theme()
    rng = np.random.default_rng(seed)

    fraud_idx = np.where(accounts_df["ground_truth_fraud"].to_numpy() == 1)[0]
    normal_idx = np.where(accounts_df["ground_truth_fraud"].to_numpy() == 0)[0]
    top_norm_order = normal_idx[np.argsort(-risk_scores[normal_idx])]
    ctx_norm = np.concatenate([top_norm_order[:16], rng.choice(top_norm_order[16:], size=min(44, max(0, len(top_norm_order) - 16)), replace=False)])
    selected = np.unique(np.concatenate([fraud_idx, ctx_norm]))

    pos = _ring_grid_layout(accounts_df, selected, seed=seed)

    fig, ax = plt.subplots(figsize=(13.5, 9.0), dpi=160)
    ax.set_axis_off()

    sub_tx = graph.adj_undir_tx[selected][:, selected].toarray()
    sub_inf = graph.adj_infra[selected][:, selected].toarray()
    m = len(selected)
    rids = accounts_df["ground_truth_ring_id"].to_numpy()[selected]
    for i in range(m):
        for j in range(i + 1, m):
            same_ring = pd.notna(rids[i]) and rids[i] == rids[j]
            if sub_tx[i, j] > 0:
                ax.plot(
                    [pos[i, 0], pos[j, 0]],
                    [pos[i, 1], pos[j, 1]],
                    color="#94a3b8" if same_ring else "#475569",
                    alpha=0.72 if same_ring else 0.14,
                    linewidth=1.15 if same_ring else 0.5,
                    zorder=1,
                )
            if sub_inf[i, j] > 0:
                ax.plot(
                    [pos[i, 0], pos[j, 0]],
                    [pos[i, 1], pos[j, 1]],
                    color="#c084fc",
                    alpha=0.78 if same_ring else 0.25,
                    linewidth=1.15 if same_ring else 0.5,
                    linestyle="--",
                    zorder=2,
                )

    # Subtle ring labels centered above each cluster
    drawn_rings: dict[str, list[int]] = {}
    for li in range(m):
        if pd.notna(rids[li]):
            drawn_rings.setdefault(str(rids[li]), []).append(li)
    for rid, members in drawn_rings.items():
        cx = float(np.mean(pos[members, 0]))
        cy = float(np.max(pos[members, 1])) + 0.25
        ax.text(cx, cy, rid.replace("RING_", "R"), ha="center", va="bottom", fontsize=7.6, color="#cbd5e1", fontweight="bold")

    typologies = accounts_df["ground_truth_typology"].to_numpy()[selected]
    scores_sub = risk_scores[selected]
    for typ in ["normal", "circular_layering", "mule_funnel", "shared_infra_cluster", "collusive_merchant", "bust_out_syndicate"]:
        mask = typologies == typ
        if not np.any(mask):
            continue
        sizes = 42 + (scores_sub[mask] ** 1.35) * 0.26
        alpha = 0.62 if typ == "normal" else 0.96
        edgecol = "#0f172a" if typ == "normal" else "#f8fafc"
        lw = 0.45 if typ == "normal" else 0.9
        ax.scatter(
            pos[mask, 0],
            pos[mask, 1],
            s=sizes,
            c=TYPOLOGY_COLORS[typ],
            alpha=alpha,
            edgecolors=edgecol,
            linewidths=lw,
            label=f"{TYPOLOGY_LABELS[typ]} (n={int(mask.sum())})",
            zorder=3 if typ == "normal" else 4,
        )

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#94a3b8", lw=1.4, label="Transaction edge"))
    handles.append(Line2D([0], [0], color="#c084fc", lw=1.4, linestyle="--", label="Shared device / IP edge"))
    labels.extend(["Transaction edge", "Shared device / IP edge"])
    ax.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, frameon=True, fontsize=8.8)

    ax.set_title(
        "FraudGraph AI — All 22 Coordinated Fraud Rings by Typology (with Sampled Normal Context)\nNode size scales with Hybrid Fraud Risk Score (0–100); faint cross-edges show camouflage transfers",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(
    model_metrics: dict[str, dict[str, Any]],
    model_curves: dict[str, dict[str, list[float]]],
    output_path: Path,
) -> None:
    """Plot ROC curves, Precision-Recall curves, and PR-AUC / Recall@50 comparison on unseen test rings."""
    _apply_dark_theme()
    palette = {
        "SQL Rules Only": "#94a3b8",
        "Tabular LogReg (SQL)": "#64748b",
        "Tabular GBDT (SQL)": "#38bdf8",
        "Unsupervised Graph Anomaly": "#a855f7",
        "GraphSAGE-3x GNN (NumPy)": "#22c55e",
        "GraphSAGE+Diff (NumPy)": "#10b981",
        "Graph GBDT (SQL+Graph)": "#f59e0b",
        "GraphSAGE GNN (NumPy)": "#22c55e",
        "FraudGraph Hybrid Ensemble": "#f43f5e",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)

    # Panel 1: ROC curves
    ax_roc = axes[0]
    for name, cdata in model_curves.items():
        auc_val = model_metrics[name]["roc_auc"]
        lw = 2.6 if "Hybrid" in name or "GraphSAGE" in name else 1.6
        ax_roc.plot(cdata["fpr"], cdata["tpr"], color=palette.get(name, "#e2e8f0"), lw=lw, label=f"{name} ({auc_val:.3f})")
    ax_roc.plot([0, 1], [0, 1], "--", color="#475569", lw=1.0)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve (Unseen Test Rings)", fontweight="bold")
    ax_roc.grid(True)
    ax_roc.legend(loc="lower right", fontsize=7.6)

    # Panel 2: Precision-Recall curves
    ax_pr = axes[1]
    for name, cdata in model_curves.items():
        ap = model_metrics[name]["pr_auc"]
        lw = 2.6 if "Hybrid" in name or "GraphSAGE" in name else 1.6
        ax_pr.plot(cdata["recall"], cdata["precision"], color=palette.get(name, "#e2e8f0"), lw=lw, label=f"{name} ({ap:.3f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curve (Imbalanced Test)", fontweight="bold")
    ax_pr.grid(True)
    ax_pr.legend(loc="lower left", fontsize=7.6)

    # Panel 3: Grouped bar chart of PR-AUC and Recall@50
    ax_bar = axes[2]
    names = list(model_metrics.keys())
    short_names = [
        n.replace("FraudGraph Hybrid Ensemble", "Hybrid Ensemble")
        .replace("GraphSAGE-3x GNN (NumPy)", "GraphSAGE-3x")
        .replace("GraphSAGE+Diff (NumPy)", "GraphSAGE+Diff")
        .replace("GraphSAGE GNN (NumPy)", "GraphSAGE GNN")
        .replace("Graph GBDT (SQL+Graph)", "GBDT (SQL+Graph)")
        .replace("Unsupervised Graph Anomaly", "Unsup. Graph")
        .replace("Tabular GBDT (SQL)", "Tabular GBDT")
        .replace("Tabular LogReg (SQL)", "Tabular LogReg")
        .replace("SQL Rules Only", "SQL Rules")
        for n in names
    ]
    y_pos = np.arange(len(names))
    pr_aucs = [model_metrics[n]["pr_auc"] for n in names]
    rec50 = [model_metrics[n].get("recall_at_50", 0.0) for n in names]

    h = 0.36
    b1 = ax_bar.barh(y_pos + h / 2, pr_aucs, height=h, color="#f43f5e", label="PR-AUC")
    b2 = ax_bar.barh(y_pos - h / 2, rec50, height=h, color="#38bdf8", label="Recall@50")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(short_names, fontsize=8.5)
    ax_bar.set_xlim(0.0, 1.08)
    ax_bar.set_xlabel("Score")
    ax_bar.set_title("PR-AUC vs. Recall@50", fontweight="bold")
    ax_bar.grid(True, axis="x")
    ax_bar.legend(loc="lower right", fontsize=8.5)

    for rect in b1:
        w = rect.get_width()
        ax_bar.text(w + 0.012, rect.get_y() + rect.get_height() / 2, f"{w:.2f}", va="center", fontsize=7.5, color=TEXT_LIGHT)
    for rect in b2:
        w = rect.get_width()
        ax_bar.text(w + 0.012, rect.get_y() + rect.get_height() / 2, f"{w:.2f}", va="center", fontsize=7.5, color=TEXT_MUTED)

    fig.suptitle("Temporal Inductive Benchmark — Zero Future Leakage (Train: Days 0–19 | Test: Unseen Rings Days 20–29)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_typology_and_features(
    typology_breakdown: dict[str, dict[str, Any]],
    top_features: list[tuple[str, float]],
    output_path: Path,
) -> None:
    """Plot detection rate per fraud typology alongside top predictive graph/SQL signals."""
    _apply_dark_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)

    typs = [t for t in ["circular_layering", "mule_funnel", "shared_infra_cluster", "collusive_merchant", "bust_out_syndicate"] if t in typology_breakdown]
    overall_rates = [typology_breakdown[t]["overall_rate"] * 100.0 for t in typs]
    test_rates = [typology_breakdown[t]["test_rate"] * 100.0 for t in typs]
    x = np.arange(len(typs))
    w = 0.36
    bars1 = ax1.bar(x - w / 2, overall_rates, width=w, color="#38bdf8", label="All Rings (30d)")
    bars2 = ax1.bar(x + w / 2, test_rates, width=w, color="#f43f5e", label="Unseen Test Rings (Days 20–29)")
    ax1.set_xticks(x)
    short_typs = {
        "circular_layering": "Circular\nLayering",
        "mule_funnel": "Mule Funnel\n(Smurfing)",
        "shared_infra_cluster": "Shared-Infra\nCluster",
        "collusive_merchant": "Collusive\nMerchant",
        "bust_out_syndicate": "Bust-Out\nSyndicate",
    }
    ax1.set_xticklabels([short_typs[t] for t in typs], fontsize=8.8)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Account Detection Rate (%)")
    ax1.set_title("Detection Recall by Fraud Typology", fontweight="bold")
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower right", fontsize=8.2)

    for b in list(bars1) + list(bars2):
        val = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.8)

    if "normal" in typology_breakdown:
        fpr_pct = typology_breakdown["normal"]["overall_rate"] * 100.0
        ax1.text(0.02, 0.96, f"Normal Account FPR: {fpr_pct:.2f}%", transform=ax1.transAxes, va="top", fontsize=8.5, color="#cbd5e1", bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_DARK, edgecolor=GRID_COLOR))

    # Top feature importance (absolute standardized signal correlation / GBDT permutation)
    feats = [f[0] for f in top_features[:14]][::-1]
    vals = [f[1] for f in top_features[:14]][::-1]
    colors = ["#f59e0b" if fn.startswith("graph_") else "#22c55e" if fn.startswith("sql_") else "#38bdf8" for fn in feats]
    ax2.barh(np.arange(len(feats)), vals, color=colors)
    ax2.set_yticks(np.arange(len(feats)))
    ax2.set_yticklabels(feats, fontsize=8.5)
    ax2.set_xlabel("Relative Predictive Importance (Permutation)")
    ax2.set_title("Top Graph & SQL Fraud Signals", fontweight="bold")
    ax2.grid(True, axis="x")

    legend_patches = [
        mpatches.Patch(color="#f59e0b", label="Graph / Topology Signal"),
        mpatches.Patch(color="#38bdf8", label="SQL Window Behavioral Feature"),
        mpatches.Patch(color="#22c55e", label="SQL Typology Flag"),
    ]
    ax2.legend(handles=legend_patches, loc="lower right", fontsize=7.8)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_temporal_burst_patterns(
    transactions_df: pd.DataFrame,
    train_day_cutoff: int,
    reporting_threshold: float,
    output_path: Path,
) -> None:
    """Plot daily fraud vs normal transaction volume and sub-threshold structuring spike."""
    _apply_dark_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)

    daily = (
        transactions_df.assign(is_fraud_lbl=np.where(transactions_df["is_fraud_tx"] == 1, "fraud", "normal"))
        .groupby(["day_index", "is_fraud_lbl"])["amount"]
        .sum()
        .unstack(fill_value=0.0)
        / 1000.0
    )
    days = daily.index.to_numpy()
    norm_vol = daily.get("normal", pd.Series(0.0, index=daily.index)).to_numpy()
    fraud_vol = daily.get("fraud", pd.Series(0.0, index=daily.index)).to_numpy()

    ax1.bar(days, norm_vol, color="#334155", label="Normal Activity")
    ax1.bar(days, fraud_vol, bottom=norm_vol, color="#f43f5e", label="Coordinated Fraud Rings")
    ax1.axvline(train_day_cutoff - 0.5, color="#f59e0b", linestyle="--", lw=2.0, label=f"Temporal Split (Day {train_day_cutoff})")
    ax1.set_xlabel("Simulation Day Index")
    ax1.set_ylabel("Daily Volume ($ Thousands)")
    ax1.set_title("Daily Transaction Volume & Temporal Split", fontweight="bold")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", fontsize=8.3)

    # Structuring amount spike near $10k reporting threshold
    scoped_n = transactions_df[(transactions_df["is_fraud_tx"] == 0) & (transactions_df["amount"] >= 1500) & (transactions_df["amount"] <= 14000)]["amount"]
    scoped_f = transactions_df[(transactions_df["is_fraud_tx"] == 1) & (transactions_df["amount"] >= 1500) & (transactions_df["amount"] <= 14000)]["amount"]
    bins = np.linspace(1500, 14000, 32)
    ax2.hist(scoped_n, bins=bins, density=True, alpha=0.55, color="#38bdf8", label="Normal Transfers (USD 1.5k–14k)")
    ax2.hist(scoped_f, bins=bins, density=True, alpha=0.68, color="#f43f5e", label="Fraud Ring Transfers")
    ax2.axvline(reporting_threshold, color="#facc15", linestyle="--", lw=2.0, label=f"Reporting Limit (${reporting_threshold:,.0f})")
    ax2.set_xlabel("Transaction Amount (USD)")
    ax2.set_ylabel("Normalized Density")
    ax2.set_title("Structuring / Smurfing Clustering Below Reporting Limit", fontweight="bold")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", fontsize=8.2)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_ring_case_study(
    accounts_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Annotate one detected test-window circular layering ring and one mule funnel ring."""
    _apply_dark_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=160)
    score_map = alerts_df.set_index("account_id")["risk_score"].to_dict()

    def pick_ring(typology: str) -> str | None:
        sub = accounts_df[(accounts_df["ground_truth_typology"] == typology) & (accounts_df["active_window"] == "test")]
        if sub.empty:
            sub = accounts_df[accounts_df["ground_truth_typology"] == typology]
        return str(sub["ground_truth_ring_id"].iloc[0]) if not sub.empty else None

    # Panel 1: Circular layering ring arranged in actual directed cycle order
    circ_rid = pick_ring("circular_layering")
    ax1.set_axis_off()
    if circ_rid:
        r_tx = transactions_df[(transactions_df["ring_id"] == circ_rid) & (transactions_df["dst_account_id"].notna())].sort_values("timestamp")
        nodes: list[str] = []
        for _, row in r_tx.iterrows():
            s, d = row["src_account_id"], row["dst_account_id"]
            if s not in nodes:
                nodes.append(s)
            if d not in nodes:
                nodes.append(d)
        k = len(nodes)
        angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, k, endpoint=False)
        pos = {n: np.array([np.cos(a), np.sin(a)]) for n, a in zip(nodes, angles)}

        edge_agg = r_tx.groupby(["src_account_id", "dst_account_id"], as_index=False).agg(total_amt=("amount", "sum"), cnt=("tx_id", "count"))
        for _, row in edge_agg.iterrows():
            u, v = row["src_account_id"], row["dst_account_id"]
            p1, p2 = pos[u], pos[v]
            is_perimeter = (nodes.index(v) == (nodes.index(u) + 1) % k)
            rad_curve = 0.14 if is_perimeter else 0.22
            col = "#f43f5e" if is_perimeter else "#fb7185"
            ls = "-" if is_perimeter else "--"
            ax1.annotate(
                "",
                xy=p2 * 0.78 + p1 * 0.22,
                xytext=p1 * 0.78 + p2 * 0.22,
                arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0 if is_perimeter else 1.3, linestyle=ls, alpha=0.88, connectionstyle=f"arc3,rad={rad_curve}"),
            )
            mid = (p1 + p2) * 0.50
            if is_perimeter:
                out_vec = mid / (np.linalg.norm(mid) + 1e-8)
                lbl_pos = mid + out_vec * 0.22
            else:
                lbl_pos = mid * 0.85
            ax1.text(lbl_pos[0], lbl_pos[1], f"${row['total_amt']:,.0f}", fontsize=7.2, ha="center", va="center", color="#fecdd3", bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_DARK, edgecolor=col, alpha=0.9))

        for n in nodes:
            p = pos[n]
            sc = score_map.get(n, 0.0)
            ax1.scatter(p[0], p[1], s=1450, color="#f43f5e", edgecolors="#f8fafc", linewidths=1.5, zorder=5)
            short_id = n.replace("ACC_", "")
            ax1.text(p[0], p[1], f"{short_id}\n{sc:.0f}", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#f8fafc", zorder=6)
        ax1.set_xlim(-1.55, 1.55)
        ax1.set_ylim(-1.48, 1.48)
        ax1.set_title(f"Case Study A: Circular Layering ({circ_rid}, Unseen Test)\nOrdered by cycle hop sequence; node shows ID & Hybrid Risk Score", fontsize=10.6, fontweight="bold")

    # Panel 2: Mule funnel (layered feeders -> hubs -> exits)
    mule_rid = pick_ring("mule_funnel")
    ax2.set_axis_off()
    if mule_rid:
        r_tx = transactions_df[(transactions_df["ring_id"] == mule_rid) & (transactions_df["dst_account_id"].notna())]
        in_cnt = r_tx.groupby("dst_account_id")["src_account_id"].nunique()
        out_cnt = r_tx.groupby("src_account_id")["dst_account_id"].nunique()
        nodes = sorted(set(r_tx["src_account_id"].tolist()) | set(r_tx["dst_account_id"].tolist()))
        hubs = [n for n in nodes if in_cnt.get(n, 0) >= 2 and out_cnt.get(n, 0) >= 1]
        feeders = [n for n in nodes if n not in hubs and out_cnt.get(n, 0) >= 1 and in_cnt.get(n, 0) == 0]
        exits = [n for n in nodes if n not in hubs and n not in feeders]

        pos = {}
        for i, n in enumerate(feeders):
            pos[n] = np.array([-1.05, np.linspace(0.95, -0.95, max(len(feeders), 1))[i] if len(feeders) > 1 else 0.0])
        for i, n in enumerate(hubs):
            pos[n] = np.array([0.0, np.linspace(0.42, -0.42, max(len(hubs), 1))[i] if len(hubs) > 1 else 0.0])
        for i, n in enumerate(exits):
            pos[n] = np.array([1.05, np.linspace(0.75, -0.75, max(len(exits), 1))[i] if len(exits) > 1 else 0.0])

        edge_agg = r_tx.groupby(["src_account_id", "dst_account_id"], as_index=False).agg(total_amt=("amount", "sum"))
        for _, row in edge_agg.iterrows():
            u, v = row["src_account_id"], row["dst_account_id"]
            if u not in pos or v not in pos:
                continue
            p1, p2 = pos[u], pos[v]
            col = "#f59e0b" if u in feeders else "#ef4444"
            ax2.annotate(
                "",
                xy=p2 * 0.88 + p1 * 0.12,
                xytext=p1 * 0.88 + p2 * 0.12,
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.45, alpha=0.82),
            )

        for role_nodes, col, lbl in [(feeders, "#f59e0b", "Feeders (Smurfing)"), (hubs, "#ef4444", "Mule Hub(s)"), (exits, "#a855f7", "Cash-Out Exits")]:
            for n in role_nodes:
                p = pos[n]
                sc = score_map.get(n, 0.0)
                ax2.scatter(p[0], p[1], s=1200 if col == "#ef4444" else 920, color=col, edgecolors="#f8fafc", linewidths=1.3, zorder=5)
                ax2.text(p[0], p[1], f"{n.replace('ACC_', '')}\n{sc:.0f}", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#f8fafc", zorder=6)
        handles = [
            mpatches.Patch(color="#f59e0b", label="Smurfing Feeders"),
            mpatches.Patch(color="#ef4444", label="Mule Hub(s)"),
            mpatches.Patch(color="#a855f7", label="Exit / Cash-Out Accounts"),
        ]
        ax2.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.8, bbox_to_anchor=(0.5, -0.06))
        ax2.set_xlim(-1.40, 1.40)
        ax2.set_ylim(-1.25, 1.25)
        ax2.set_title(f"Case Study B: Mule Funnel / Smurfing ({mule_rid}, Unseen Test)\nSub-threshold fan-in aggregated & drained rapidly to exits", fontsize=10.8, fontweight="bold")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_interactive_dashboard(
    graph: FinancialGraph,
    accounts_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    detected_rings: list[dict[str, Any]],
    metrics_payload: dict[str, Any],
    output_path: Path,
    seed: int = 42,
) -> None:
    """Emit a self-contained offline interactive HTML5 Canvas fraud graph explorer."""
    rng = np.random.default_rng(seed)
    alert_map = alerts_df.set_index("account_id").to_dict(orient="index")
    risk_vec = alerts_df.set_index("account_id")["risk_score"].reindex(graph.account_ids).fillna(0.0).to_numpy()

    # Keep graph crisp & smooth in browser: all flagged/fraud accounts + 70 context normal accounts
    flagged_or_fraud = np.where((risk_vec >= 42.0) | (accounts_df["ground_truth_fraud"].to_numpy() == 1))[0]
    others = np.setdiff1d(np.arange(len(graph.account_ids)), flagged_or_fraud)
    ctx = rng.choice(others, size=min(70, len(others)), replace=False) if len(others) > 0 else np.array([], dtype=int)
    selected = np.unique(np.concatenate([flagged_or_fraud, ctx]))
    local_map = {int(g): i for i, g in enumerate(selected)}

    sub_adj = graph.adj_undir_combined[selected][:, selected].toarray()
    pos = _spring_layout(sub_adj, seed=seed, iterations=120, k_scale=1.15)

    nodes_payload = []
    for i, g_idx in enumerate(selected):
        aid = graph.account_ids[int(g_idx)]
        a_row = alert_map.get(aid, {})
        acc_row = accounts_df.iloc[int(g_idx)]
        reasons = json.loads(a_row.get("reason_codes_json", "[]")) if a_row else []
        nodes_payload.append(
            {
                "id": aid,
                "x": round(float(pos[i, 0]), 4),
                "y": round(float(pos[i, 1]), 4),
                "risk": round(float(a_row.get("risk_score", 0.0)), 1),
                "tier": str(a_row.get("risk_tier", "LOW")),
                "ring": a_row.get("detected_ring_id") or "",
                "typology": str(acc_row["ground_truth_typology"]),
                "window": str(acc_row["active_window"]),
                "gnn": round(float(a_row.get("graphsage_prob", 0.0)) * 100.0, 1),
                "gbdt": round(float(a_row.get("gbdt_prob", 0.0)) * 100.0, 1),
                "unsup": round(float(a_row.get("unsupervised_score", 0.0)) * 100.0, 1),
                "sql": round(float(a_row.get("sql_typology_score", 0.0)) * 100.0, 1),
                "vol": round(float(a_row.get("total_volume_usd", 0.0)), 2),
                "reasons": reasons,
            }
        )

    edges_payload = []
    tx_coo = graph.adj_dir_weight[selected][:, selected].tocoo()
    for r, c, v in zip(tx_coo.row, tx_coo.col, tx_coo.data):
        if r != c:
            edges_payload.append({"s": int(r), "t": int(c), "k": "tx", "w": round(float(v), 2)})
    inf_coo = graph.adj_infra[selected][:, selected].tocoo()
    for r, c, v in zip(inf_coo.row, inf_coo.col, inf_coo.data):
        if r < c:
            edges_payload.append({"s": int(r), "t": int(c), "k": "infra", "w": round(float(v), 2)})

    summary = metrics_payload["dataset_summary"]
    hybrid_m = metrics_payload["models"].get("FraudGraph Hybrid Ensemble", {})
    ring_m = metrics_payload["ring_detection"]

    embedded = {
        "nodes": nodes_payload,
        "edges": edges_payload,
        "rings": detected_rings[:15],
        "models": metrics_payload["models"],
        "colors": TYPOLOGY_COLORS,
    }
    data_json = json.dumps(embedded, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>FraudGraph AI — Interactive Fraud Ring Explorer</title>
<style>
  :root {{
    --bg: #0b1220; --panel: #111b2e; --border: #263449;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #f43f5e;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ padding: 14px 20px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: #0d1628; }}
  header h1 {{ margin: 0; font-size: 18px; letter-spacing: 0.3px; }}
  header span {{ font-size: 12px; color: var(--muted); }}
  .kpis {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; padding: 12px 20px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 3px; }}
  .main {{ display: grid; grid-template-columns: 1fr 360px; gap: 12px; padding: 0 20px 18px; height: calc(100vh - 150px); min-height: 520px; }}
  .canvas-wrap {{ position: relative; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  .toolbar {{ position: absolute; top: 10px; left: 10px; display: flex; gap: 6px; flex-wrap: wrap; z-index: 5; }}
  .btn {{ background: rgba(15,23,42,.88); color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 5px 9px; font-size: 11px; cursor: pointer; }}
  .btn.active {{ border-color: var(--accent); background: rgba(244,63,94,.22); }}
  .legend {{ position: absolute; bottom: 10px; left: 10px; background: rgba(11,18,32,.86); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 11px; display: flex; gap: 10px; flex-wrap: wrap; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
  .side {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; overflow-y: auto; }}
  .side h2 {{ font-size: 14px; margin: 0 0 10px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .bar-row {{ margin: 7px 0; font-size: 12px; }}
  .bar-bg {{ height: 8px; background: #1e293b; border-radius: 4px; overflow: hidden; margin-top: 3px; }}
  .bar-fill {{ height: 100%; border-radius: 4px; }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; margin: 2px 3px 2px 0; background: #1e293b; border: 1px solid #334155; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 8px; }}
  th, td {{ text-align: left; padding: 5px 4px; border-bottom: 1px solid var(--border); }}
  tr:hover {{ background: #17233a; cursor: pointer; }}
</style>
</head>
<body>
<header>
  <h1>FraudGraph AI — Coordinated Fraud Network Explorer</h1>
  <span>Offline Self-Contained Report &middot; Pure NumPy GraphSAGE + SQLite Window Analytics</span>
</header>
<div class="kpis">
  <div class="kpi"><div class="lbl">Accounts</div><div class="val">{summary['num_accounts']:,}</div></div>
  <div class="kpi"><div class="lbl">Transactions</div><div class="val">{summary['num_transactions']:,}</div></div>
  <div class="kpi"><div class="lbl">Test PR-AUC</div><div class="val" style="color:#f43f5e">{hybrid_m.get('pr_auc', 0):.3f}</div></div>
  <div class="kpi"><div class="lbl">Test ROC-AUC</div><div class="val" style="color:#22c55e">{hybrid_m.get('roc_auc', 0):.3f}</div></div>
  <div class="kpi"><div class="lbl">Recall@50</div><div class="val" style="color:#38bdf8">{hybrid_m.get('recall_at_50', 0):.3f}</div></div>
  <div class="kpi"><div class="lbl">Rings Detected</div><div class="val" style="color:#f59e0b">{ring_m['detected_rings']}/{ring_m['total_rings']}</div></div>
</div>
<div class="main">
  <div class="canvas-wrap">
    <div class="toolbar" id="filters"></div>
    <canvas id="net"></canvas>
    <div class="legend" id="legend"></div>
  </div>
  <div class="side">
    <h2 id="panel-title">Select an Account Node</h2>
    <div id="node-detail" style="font-size:12px;color:var(--muted);">Click any node in the graph to inspect GraphSAGE, GBDT, Unsupervised, and SQL typology signal decomposition plus explainable reason codes.</div>
    <h2 style="margin-top:16px;">Top Detected Fraud Rings</h2>
    <table id="ring-table"><thead><tr><th>Ring</th><th>Size</th><th>Avg Risk</th><th>Volume</th></tr></thead><tbody></tbody></table>
    <h2 style="margin-top:16px;">Model Benchmark (Unseen Test)</h2>
    <table id="model-table"><thead><tr><th>Model</th><th>PR-AUC</th><th>ROC</th><th>R@50</th></tr></thead><tbody></tbody></table>
  </div>
</div>
<script>
const DATA = {data_json};
const canvas = document.getElementById('net');
const ctx = canvas.getContext('2d');
let activeTypology = 'all';
let selectedIdx = null;
let highlightRing = '';
let scale = 1.0, panX = 0, panY = 0, dragging = false, lastX = 0, lastY = 0;

function resize() {{
  canvas.width = canvas.parentElement.clientWidth * window.devicePixelRatio;
  canvas.height = canvas.parentElement.clientHeight * window.devicePixelRatio;
  ctx.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
  draw();
}}
window.addEventListener('resize', resize);

function worldToScreen(x, y) {{
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const r = Math.min(w, h) * 0.42 * scale;
  return [w / 2 + panX + x * r, h / 2 + panY + y * r];
}}

function draw() {{
  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.clearRect(0, 0, w, h);
  DATA.edges.forEach(e => {{
    const a = DATA.nodes[e.s], b = DATA.nodes[e.t];
    if (activeTypology !== 'all' && a.typology !== activeTypology && b.typology !== activeTypology) return;
    const [x1, y1] = worldToScreen(a.x, a.y);
    const [x2, y2] = worldToScreen(b.x, b.y);
    ctx.beginPath();
    ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
    if (e.k === 'infra') {{
      ctx.setLineDash([4, 4]); ctx.strokeStyle = 'rgba(192,132,252,0.48)'; ctx.lineWidth = 1.1;
    }} else {{
      ctx.setLineDash([]); ctx.strokeStyle = 'rgba(100,116,139,0.28)'; ctx.lineWidth = 0.9;
    }}
    ctx.stroke();
  }});
  ctx.setLineDash([]);

  DATA.nodes.forEach((n, idx) => {{
    const show = (activeTypology === 'all' || n.typology === activeTypology);
    const inRing = !highlightRing || n.ring === highlightRing;
    const [x, y] = worldToScreen(n.x, n.y);
    const rad = Math.max(4, Math.min(13, 4 + n.risk * 0.085));
    ctx.globalAlpha = show ? (inRing ? 0.95 : 0.16) : 0.08;
    ctx.beginPath();
    ctx.arc(x, y, rad, 0, Math.PI * 2);
    ctx.fillStyle = DATA.colors[n.typology] || '#64748b';
    ctx.fill();
    if (idx === selectedIdx || (highlightRing && n.ring === highlightRing)) {{
      ctx.strokeStyle = '#f8fafc'; ctx.lineWidth = 2.0; ctx.stroke();
    }}
  }});
  ctx.globalAlpha = 1;
}}

function showNode(idx) {{
  selectedIdx = idx;
  const n = DATA.nodes[idx];
  document.getElementById('panel-title').textContent = n.id + ' (' + n.tier + ' - ' + n.risk + '/100)';
  const bar = (lbl, val, col) => `<div class="bar-row"><div style="display:flex;justify-content:space-between"><span>${{lbl}}</span><b>${{val}}%</b></div><div class="bar-bg"><div class="bar-fill" style="width:${{Math.min(100,val)}}%;background:${{col}}"></div></div></div>`;
  const pills = (n.reasons || []).map(r => `<span class="pill">${{r}}</span>`).join('') || '<span class="pill">NO_FLAGS</span>';
  document.getElementById('node-detail').innerHTML =
    `<div style="margin-bottom:8px;color:#e2e8f0">Typology: <b>${{n.typology}}</b> &middot; Ring: <b>${{n.ring || 'N/A'}}</b> &middot; Volume: <b>$${{n.vol.toLocaleString()}}</b></div>`
    + bar('GraphSAGE GNN', n.gnn, '#22c55e')
    + bar('GBDT (SQL+Graph)', n.gbdt, '#f59e0b')
    + bar('Unsupervised Graph Anomaly', n.unsup, '#a855f7')
    + bar('SQL Typology Hits', n.sql, '#38bdf8')
    + `<div style="margin-top:8px"><div style="font-size:11px;color:#94a3b8;margin-bottom:4px">Reason Codes</div>${{pills}}</div>`;
  draw();
}}

canvas.addEventListener('mousedown', e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  panX += e.clientX - lastX; panY += e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY; draw();
}});
canvas.addEventListener('wheel', e => {{
  e.preventDefault();
  scale = Math.max(0.45, Math.min(4.0, scale * (e.deltaY < 0 ? 1.12 : 0.89)));
  draw();
}});
canvas.addEventListener('click', e => {{
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let best = null, bestD = 16;
  DATA.nodes.forEach((n, idx) => {{
    const [x, y] = worldToScreen(n.x, n.y);
    const d = Math.hypot(mx - x, my - y);
    if (d < bestD) {{ bestD = d; best = idx; }}
  }});
  if (best !== null) showNode(best);
}});

// Filters & Legend
const filterBox = document.getElementById('filters');
['all', 'circular_layering', 'mule_funnel', 'shared_infra_cluster', 'collusive_merchant', 'bust_out_syndicate'].forEach(t => {{
  const b = document.createElement('button');
  b.className = 'btn' + (t === 'all' ? ' active' : '');
  b.textContent = t === 'all' ? 'All Rings' : t.replace(/_/g, ' ');
  b.onclick = () => {{
    activeTypology = t; highlightRing = '';
    filterBox.querySelectorAll('.btn').forEach(x => x.classList.remove('active'));
    b.classList.add('active'); draw();
  }};
  filterBox.appendChild(b);
}});
const leg = document.getElementById('legend');
Object.entries(DATA.colors).forEach(([k, c]) => {{
  leg.innerHTML += `<span><i class="dot" style="background:${{c}}"></i>${{k.replace(/_/g,' ')}}</span>`;
}});

const rBody = document.querySelector('#ring-table tbody');
DATA.rings.forEach(r => {{
  const tr = document.createElement('tr');
  tr.innerHTML = `<td>${{r.detected_ring_id}}</td><td>${{r.size}}</td><td>${{r.avg_risk_score}}</td><td>$${{Math.round(r.internal_volume_usd).toLocaleString()}}</td>`;
  tr.onclick = () => {{ highlightRing = (highlightRing === r.detected_ring_id ? '' : r.detected_ring_id); draw(); }};
  rBody.appendChild(tr);
}});

const mBody = document.querySelector('#model-table tbody');
Object.entries(DATA.models).forEach(([name, m]) => {{
  const tr = document.createElement('tr');
  const shortN = name.replace('FraudGraph ', '').replace(' (NumPy)', '');
  tr.innerHTML = `<td>${{shortN}}</td><td><b>${{m.pr_auc.toFixed(3)}}</b></td><td>${{m.roc_auc.toFixed(3)}}</td><td>${{(m.recall_at_50||0).toFixed(3)}}</td>`;
  mBody.appendChild(tr);
}});
resize();
</script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
