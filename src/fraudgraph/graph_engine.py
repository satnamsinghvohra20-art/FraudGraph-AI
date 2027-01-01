"""Sparse-matrix financial graph engine, cycle detector, spectral embeddings, and community detection.

Implemented purely on NumPy and SciPy sparse matrices for fast, deterministic execution
with zero heavy graph-library overhead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import TruncatedSVD


@dataclass
class FinancialGraph:
    """Point-in-time multi-layer financial network representation."""

    account_ids: list[str]
    id_to_idx: dict[str, int]
    adj_dir_count: sparse.csr_matrix
    adj_dir_weight: sparse.csr_matrix
    adj_undir_tx: sparse.csr_matrix
    adj_undir_combined: sparse.csr_matrix
    adj_infra: sparse.csr_matrix
    adj_norm_sage: sparse.csr_matrix
    detected_cycles: list[tuple[str, ...]]


def _row_normalize(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    """Row-normalize a non-negative sparse matrix (safe for zero-degree isolated nodes)."""
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    inv = np.where(row_sums > 0.0, 1.0 / np.maximum(row_sums, 1e-12), 0.0)
    return sparse.diags(inv, format="csr") @ mat


def build_financial_graph(
    account_ids: list[str],
    transactions_df: pd.DataFrame,
    account_device_links_df: pd.DataFrame,
    devices_df: pd.DataFrame,
    max_day: int,
    cutoff_ts: str,
    infra_edge_weight: float = 0.65,
    max_cycle_length: int = 6,
    max_cycles_per_start: int = 15,
) -> FinancialGraph:
    """Build directed transaction graph + shared-infrastructure coordination graph."""
    n = len(account_ids)
    id_to_idx = {aid: i for i, aid in enumerate(account_ids)}

    # 1. Directed account-to-account transaction edges
    tx = transactions_df[
        (transactions_df["day_index"] < max_day)
        & (transactions_df["dst_account_id"].notna())
        & (transactions_df["src_account_id"] != transactions_df["dst_account_id"])
    ]
    if not tx.empty:
        src_idx = tx["src_account_id"].map(id_to_idx).to_numpy(dtype=np.int32)
        dst_idx = tx["dst_account_id"].map(id_to_idx).to_numpy(dtype=np.int32)
        amounts = tx["amount"].to_numpy(dtype=np.float64)
        ones = np.ones(len(tx), dtype=np.float64)
        adj_dir_count = sparse.coo_matrix((ones, (src_idx, dst_idx)), shape=(n, n)).tocsr()
        adj_dir_weight = sparse.coo_matrix((amounts, (src_idx, dst_idx)), shape=(n, n)).tocsr()
    else:
        adj_dir_count = sparse.csr_matrix((n, n), dtype=np.float64)
        adj_dir_weight = sparse.csr_matrix((n, n), dtype=np.float64)

    adj_dir_count.eliminate_zeros()
    adj_dir_weight.eliminate_zeros()

    # Log-weighted undirected transaction graph
    tx_sym = adj_dir_count + adj_dir_count.T
    tx_sym.data = np.log1p(tx_sym.data)
    adj_undir_tx = tx_sym.tocsr()

    # 2. Shared-device / IP infrastructure edges (Adamic-Adar weighted; higher for emulators)
    # Observable only via first_seen_ts <= cutoff_ts to guarantee zero leakage.
    links = account_device_links_df[account_device_links_df["first_seen_ts"] <= cutoff_ts]
    if not links.empty:
        dev_emu = devices_df.set_index("device_id")["is_emulator"].to_dict()
        grouped = links.groupby("device_id")["account_id"].apply(list)
        inf_rows: list[int] = []
        inf_cols: list[int] = []
        inf_vals: list[float] = []
        for dev_id, members in grouped.items():
            uniq = [id_to_idx[m] for m in dict.fromkeys(members) if m in id_to_idx]
            deg = len(uniq)
            if deg < 2 or deg > 25:
                continue
            emu_boost = 2.2 if int(dev_emu.get(dev_id, 0)) == 1 else 0.75
            w = float(infra_edge_weight * emu_boost / np.log1p(deg))
            for a_pos in range(deg):
                u = uniq[a_pos]
                for b_pos in range(a_pos + 1, deg):
                    v = uniq[b_pos]
                    inf_rows.extend([u, v])
                    inf_cols.extend([v, u])
                    inf_vals.extend([w, w])
        adj_infra = sparse.coo_matrix((inf_vals, (inf_rows, inf_cols)), shape=(n, n)).tocsr()
        adj_infra.sum_duplicates()
    else:
        adj_infra = sparse.csr_matrix((n, n), dtype=np.float64)

    # 3. Collusive co-merchant refund edges (two accounts both receiving refunds at same merchant)
    refund_tx = transactions_df[
        (transactions_df["day_index"] < max_day)
        & (transactions_df["merchant_id"].notna())
        & (transactions_df["tx_type"] == "refund")
    ]
    if not refund_tx.empty:
        co_rows: list[int] = []
        co_cols: list[int] = []
        co_vals: list[float] = []
        for _, grp in refund_tx.groupby("merchant_id"):
            uniq = [id_to_idx[m] for m in grp["src_account_id"].unique() if m in id_to_idx]
            deg = len(uniq)
            if deg < 2 or deg > 20:
                continue
            w = float(0.85 / np.log1p(deg))
            for a_pos in range(deg):
                u = uniq[a_pos]
                for b_pos in range(a_pos + 1, deg):
                    v = uniq[b_pos]
                    co_rows.extend([u, v])
                    co_cols.extend([v, u])
                    co_vals.extend([w, w])
        adj_merch = sparse.coo_matrix((co_vals, (co_rows, co_cols)), shape=(n, n)).tocsr()
        adj_merch.sum_duplicates()
    else:
        adj_merch = sparse.csr_matrix((n, n), dtype=np.float64)

    adj_undir_combined = (adj_undir_tx + adj_infra + adj_merch).tocsr()
    adj_undir_combined.setdiag(0.0)
    adj_undir_combined.eliminate_zeros()

    # Row-normalized neighbor-aggregation matrix for GraphSAGE message passing
    adj_norm_sage = _row_normalize(adj_undir_combined)

    # 4. Bounded directed cycle detection on transfer graph (3..max_cycle_length hops)
    cycles = detect_directed_cycles(
        adj_dir_count=adj_dir_count,
        account_ids=account_ids,
        min_length=3,
        max_length=max_cycle_length,
        max_cycles_per_start=max_cycles_per_start,
    )

    return FinancialGraph(
        account_ids=account_ids,
        id_to_idx=id_to_idx,
        adj_dir_count=adj_dir_count,
        adj_dir_weight=adj_dir_weight,
        adj_undir_tx=adj_undir_tx,
        adj_undir_combined=adj_undir_combined,
        adj_infra=adj_infra,
        adj_norm_sage=adj_norm_sage,
        detected_cycles=cycles,
    )


def compute_pagerank(
    adj_weight: sparse.csr_matrix,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-7,
    personalization: np.ndarray | None = None,
) -> np.ndarray:
    """Directed PageRank via power iteration with proper dangling-node redistribution."""
    n = adj_weight.shape[0]
    if n == 0:
        return np.array([], dtype=np.float64)

    out_sum = np.asarray(adj_weight.sum(axis=1)).ravel()
    dangling = out_sum == 0.0
    p_mat = _row_normalize(adj_weight).T.tocsr()

    if personalization is None:
        teleport = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        p = np.asarray(personalization, dtype=np.float64).copy()
        s = p.sum()
        teleport = p / s if s > 0 else np.full(n, 1.0 / n, dtype=np.float64)

    r = teleport.copy()
    for _ in range(max_iter):
        dangling_mass = r[dangling].sum()
        r_next = damping * (p_mat @ r + dangling_mass * teleport) + (1.0 - damping) * teleport
        if np.abs(r_next - r).sum() < tol:
            r = r_next
            break
        r = r_next
    return r / np.maximum(r.sum(), 1e-12)


def compute_hits(adj: sparse.csr_matrix, max_iter: int = 50, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Compute HITS hub and authority scores on the directed graph."""
    n = adj.shape[0]
    if n == 0 or adj.nnz == 0:
        return np.zeros(n), np.zeros(n)

    hub = np.full(n, 1.0 / n, dtype=np.float64)
    auth = np.full(n, 1.0 / n, dtype=np.float64)
    adj_t = adj.T.tocsr()

    for _ in range(max_iter):
        auth_next = adj_t @ hub
        a_norm = np.linalg.norm(auth_next) + 1e-12
        auth_next /= a_norm

        hub_next = adj @ auth_next
        h_norm = np.linalg.norm(hub_next) + 1e-12
        hub_next /= h_norm

        if np.linalg.norm(hub_next - hub) + np.linalg.norm(auth_next - auth) < tol:
            hub, auth = hub_next, auth_next
            break
        hub, auth = hub_next, auth_next
    return hub, auth


def detect_directed_cycles(
    adj_dir_count: sparse.csr_matrix,
    account_ids: list[str],
    min_length: int = 3,
    max_length: int = 6,
    max_cycles_per_start: int = 15,
) -> list[tuple[str, ...]]:
    """Bounded DFS simple-cycle detector finding canonical round-trip chains."""
    n = adj_dir_count.shape[0]
    adj_bin = (adj_dir_count > 0).astype(np.int8).tocsr()
    # Focus traversal strictly on strongly connected components of size >= min_length
    n_scc, scc_labels = connected_components(adj_bin, directed=True, connection="strong")
    scc_sizes = np.bincount(scc_labels, minlength=n_scc)

    indptr = adj_bin.indptr
    indices = adj_bin.indices
    cycles: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()

    for start in range(n):
        c_id = scc_labels[start]
        if scc_sizes[c_id] < min_length:
            continue
        # Only traverse nodes >= start inside the same SCC so each cycle is discovered once
        found_here = 0
        stack: list[tuple[int, list[int], int]] = [(start, [start], 0)]
        while stack and found_here < max_cycles_per_start:
            curr, path, next_pos = stack[-1]
            row_start = indptr[curr]
            row_end = indptr[curr + 1]
            if next_pos >= row_end - row_start:
                stack.pop()
                continue
            stack[-1] = (curr, path, next_pos + 1)
            nbr = int(indices[row_start + next_pos])
            if scc_labels[nbr] != c_id:
                continue
            if nbr == start and len(path) >= min_length:
                tup = tuple(account_ids[node] for node in path)
                if tup not in seen:
                    seen.add(tup)
                    cycles.append(tup)
                    found_here += 1
            elif nbr > start and nbr not in path and len(path) < max_length:
                stack.append((nbr, path + [nbr], 0))
    return cycles


def compute_local_clustering(adj_undir: sparse.csr_matrix) -> np.ndarray:
    """Exact unweighted local clustering coefficient via sparse matrix triangle counts."""
    n = adj_undir.shape[0]
    a_bin = (adj_undir > 0).astype(np.float64).tocsr()
    a_bin.setdiag(0.0)
    a_bin.eliminate_zeros()
    deg = np.asarray(a_bin.sum(axis=1)).ravel()
    # Number of closed triangles at node i is diag(A^3) / 2
    a2 = a_bin @ a_bin
    triangles = np.asarray(a2.multiply(a_bin).sum(axis=1)).ravel() * 0.5
    denom = deg * (deg - 1.0) * 0.5
    return np.where(denom > 0.0, np.clip(triangles / np.maximum(denom, 1e-12), 0.0, 1.0), 0.0)


def _shannon_entropy_rows(mat: sparse.csr_matrix) -> np.ndarray:
    """Compute Shannon entropy of edge weight distribution for each row."""
    n = mat.shape[0]
    ent = np.zeros(n, dtype=np.float64)
    indptr = mat.indptr
    data = mat.data
    for i in range(n):
        start, end = indptr[i], indptr[i + 1]
        if end - start <= 1:
            continue
        w = data[start:end]
        p = w / np.maximum(w.sum(), 1e-12)
        p = p[p > 0.0]
        ent[i] = float(-np.sum(p * np.log(p)))
    return ent


def compute_ppmi_embeddings(
    adj_undir: sparse.csr_matrix,
    dim: int = 16,
    window: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """Closed-form NetMF / DeepWalk spectral approximation via multi-hop PPMI + TruncatedSVD."""
    n = adj_undir.shape[0]
    if n == 0 or adj_undir.nnz == 0:
        return np.zeros((n, dim), dtype=np.float32)

    deg = np.asarray(adj_undir.sum(axis=1)).ravel()
    vol = float(deg.sum()) + 1e-12
    p = _row_normalize(adj_undir)

    # Multi-step transition probability sum M = (1/window) * sum_{r=1..window} P^r
    p_power = p.copy()
    m_sum = p.copy()
    for _ in range(1, max(1, window)):
        p_power = (p_power @ p).tocsr()
        m_sum = (m_sum + p_power).tocsr()
    m_sum = m_sum * (1.0 / max(1, window))

    # Compute sparse PPMI entries: max(0, log(M_ij * vol / d_j))
    m_coo = m_sum.tocoo()
    denom = np.maximum(deg[m_coo.col], 1e-12)
    ratio = (m_coo.data * vol) / denom
    pmi = np.log(np.maximum(ratio, 1e-12))
    pos_mask = pmi > 0.0
    ppmi = sparse.csr_matrix(
        (pmi[pos_mask], (m_coo.row[pos_mask], m_coo.col[pos_mask])),
        shape=(n, n),
        dtype=np.float64,
    )

    n_comp = min(dim, max(1, n - 2))
    if ppmi.nnz < n_comp + 2:
        return np.zeros((n, dim), dtype=np.float32)

    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    emb = svd.fit_transform(ppmi)
    if n_comp < dim:
        pad = np.zeros((n, dim - n_comp), dtype=np.float64)
        emb = np.hstack([emb, pad])
    # L2-normalize non-zero rows for stability
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = np.where(norms > 1e-8, emb / np.maximum(norms, 1e-8), 0.0)
    return emb.astype(np.float32)


def extract_graph_features(
    graph: FinancialGraph,
    sql_df: pd.DataFrame,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-7,
    embedding_dim: int = 16,
    ppmi_window: int = 2,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute topological metrics, cycle signals, neighbor aggregates, and PPMI embeddings."""
    n = len(graph.account_ids)
    a_cnt = graph.adj_dir_count
    a_wt = graph.adj_dir_weight
    a_comb = graph.adj_undir_combined

    out_deg = np.asarray((a_cnt > 0).sum(axis=1)).ravel().astype(np.float64)
    in_deg = np.asarray((a_cnt > 0).sum(axis=0)).ravel().astype(np.float64)
    comb_deg = np.asarray((a_comb > 0).sum(axis=1)).ravel().astype(np.float64)
    infra_deg = np.asarray((graph.adj_infra > 0).sum(axis=1)).ravel().astype(np.float64)
    infra_strength = np.asarray(graph.adj_infra.sum(axis=1)).ravel().astype(np.float64)

    out_strength = np.asarray(a_wt.sum(axis=1)).ravel()
    in_strength = np.asarray(a_wt.sum(axis=0)).ravel()

    # Reciprocity: fraction of neighbors with bidirectional edges
    a_bin = (a_cnt > 0).astype(np.float64).tocsr()
    mutual = a_bin.multiply(a_bin.T)
    mutual_deg = np.asarray(mutual.sum(axis=1)).ravel()
    total_uniq_dir = np.asarray(((a_bin + a_bin.T) > 0).sum(axis=1)).ravel()
    reciprocity = np.where(total_uniq_dir > 0, mutual_deg / np.maximum(total_uniq_dir, 1e-12), 0.0)

    # Centrality
    pr = compute_pagerank(a_wt, damping=damping, max_iter=max_iter, tol=tol)
    pr_comb = compute_pagerank(a_comb, damping=damping, max_iter=max_iter, tol=tol)
    hub, auth = compute_hits(a_cnt)

    # Connected components (SCC size > 1 captures circular transfer clusters!)
    n_wcc, wcc_lbl = connected_components(a_comb, directed=False)
    wcc_sizes = np.bincount(wcc_lbl, minlength=n_wcc)[wcc_lbl].astype(np.float64)

    n_scc, scc_lbl = connected_components(a_cnt, directed=True, connection="strong")
    scc_sizes = np.bincount(scc_lbl, minlength=n_scc)[scc_lbl].astype(np.float64)
    in_nontrivial_scc = (scc_sizes >= 3).astype(np.float64)

    # Clustering coefficient on transaction & combined graphs
    clust_tx = compute_local_clustering(graph.adj_undir_tx)
    clust_comb = compute_local_clustering(a_comb)

    # Counterparty flow entropy
    out_entropy = _shannon_entropy_rows(a_wt)
    in_entropy = _shannon_entropy_rows(a_wt.T.tocsr())

    # Cycle participation counts
    cycle_count = np.zeros(n, dtype=np.float64)
    max_cycle_len = np.zeros(n, dtype=np.float64)
    for cyc in graph.detected_cycles:
        clen = float(len(cyc))
        for aid in cyc:
            idx = graph.id_to_idx[aid]
            cycle_count[idx] += 1.0
            if clen > max_cycle_len[idx]:
                max_cycle_len[idx] = clen

    # 1-hop neighborhood aggregation of key SQL behavioral signals (guilt by association)
    def get_col(name: str) -> np.ndarray:
        return sql_df[name].to_numpy(dtype=np.float64) if name in sql_df.columns else np.zeros(n)

    a_norm = graph.adj_norm_sage
    nbr_night = a_norm @ get_col("night_tx_ratio")
    nbr_intl = a_norm @ get_col("intl_tx_ratio")
    nbr_struct = a_norm @ (get_col("out_structuring_count") + get_col("in_structuring_count"))
    nbr_cashout = a_norm @ get_col("cashout_ratio")
    nbr_refund = a_norm @ get_col("refund_ratio")
    nbr_pass_through = a_norm @ get_col("pass_through_ratio")
    nbr_emulator = a_norm @ get_col("uses_emulator")
    nbr_credit_util = a_norm @ get_col("max_24h_credit_util")
    nbr_volume = np.log1p(a_norm @ get_col("out_amount_total"))
    nbr_cycle_rate = a_norm @ (cycle_count > 0).astype(np.float64)
    nbr_scc_rate = a_norm @ in_nontrivial_scc

    # Spectral PPMI + TruncatedSVD embeddings
    embeddings = compute_ppmi_embeddings(a_comb, dim=embedding_dim, window=ppmi_window, seed=seed)

    feat_dict: dict[str, Any] = {
        "account_id": graph.account_ids,
        "graph_out_degree": out_deg,
        "graph_in_degree": in_deg,
        "graph_combined_degree": comb_deg,
        "graph_infra_degree": infra_deg,
        "graph_infra_strength": infra_strength,
        "graph_out_strength_log": np.log1p(out_strength),
        "graph_in_strength_log": np.log1p(in_strength),
        "graph_reciprocity": reciprocity,
        "graph_pagerank_dir": pr * n,
        "graph_pagerank_comb": pr_comb * n,
        "graph_hub_score": hub * np.sqrt(max(n, 1)),
        "graph_auth_score": auth * np.sqrt(max(n, 1)),
        "graph_wcc_size_log": np.log1p(wcc_sizes),
        "graph_scc_size": scc_sizes,
        "graph_in_nontrivial_scc": in_nontrivial_scc,
        "graph_clustering_tx": clust_tx,
        "graph_clustering_comb": clust_comb,
        "graph_out_entropy": out_entropy,
        "graph_in_entropy": in_entropy,
        "graph_cycle_count": cycle_count,
        "graph_max_cycle_len": max_cycle_len,
        "graph_nbr_night_ratio": nbr_night,
        "graph_nbr_intl_ratio": nbr_intl,
        "graph_nbr_structuring": nbr_struct,
        "graph_nbr_cashout_ratio": nbr_cashout,
        "graph_nbr_refund_ratio": nbr_refund,
        "graph_nbr_pass_through": nbr_pass_through,
        "graph_nbr_emulator_ratio": nbr_emulator,
        "graph_nbr_credit_util": nbr_credit_util,
        "graph_nbr_volume_log": nbr_volume,
        "graph_nbr_cycle_rate": nbr_cycle_rate,
        "graph_nbr_scc_rate": nbr_scc_rate,
    }
    return pd.DataFrame(feat_dict), embeddings


def _split_large_component(
    global_members: list[int],
    sub_adj: sparse.csr_matrix,
    max_ring_size: int = 16,
    min_ring_size: int = 3,
    seed: int = 42,
) -> list[list[int]]:
    """Recursively partition oversized flagged components via weighted Fiedler spectral bisection."""
    if len(global_members) <= max_ring_size:
        return [global_members] if len(global_members) >= min_ring_size else []

    n = len(global_members)
    w = sub_adj.toarray().astype(np.float64)
    w = 0.5 * (w + w.T)
    deg = w.sum(axis=1)
    # Handle any isolated sub-nodes cleanly
    if np.all(deg < 1e-12):
        return []
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    lap = np.eye(n) - (inv_sqrt[:, None] * w * inv_sqrt[None, :])
    eigvals, eigvecs = np.linalg.eigh(lap)
    # Pick first non-trivial eigenvector (Fiedler vector)
    vec = eigvecs[:, 1] if n > 1 else eigvecs[:, 0]
    med = float(np.median(vec))
    left_mask = vec <= med
    if left_mask.sum() == 0 or left_mask.sum() == n:
        left_mask = np.zeros(n, dtype=bool)
        left_mask[: n // 2] = True
    right_mask = ~left_mask

    # Check if split leaves disconnected sub-components cleanly
    out: list[list[int]] = []
    for mask in (left_mask, right_mask):
        idx_local = np.where(mask)[0]
        if len(idx_local) < min_ring_size:
            continue
        sub_m = [global_members[i] for i in idx_local]
        part_adj = sub_adj[idx_local][:, idx_local]
        n_c, c_lbl = connected_components(part_adj, directed=False)
        for cid in range(n_c):
            c_idx = np.where(c_lbl == cid)[0]
            if len(c_idx) < min_ring_size:
                continue
            c_global = [sub_m[i] for i in c_idx]
            if len(c_global) > max_ring_size and len(c_global) < len(global_members):
                out.extend(_split_large_component(c_global, part_adj[c_idx][:, c_idx], max_ring_size, min_ring_size, seed))
            else:
                out.append(c_global)
    return out


def detect_coordinated_rings(
    graph: FinancialGraph,
    risk_scores: np.ndarray,
    high_risk_threshold: float = 48.0,
    min_ring_size: int = 3,
    max_ring_size: int = 14,
) -> tuple[list[str | None], list[dict[str, Any]]]:
    """Isolate coordinated fraud rings from the high-risk induced subgraph.

    Combines connected-component extraction on high-risk coordination edges with
    weighted Fiedler spectral bisection on oversized components so separate rings
    bridged by a single camouflage transfer split cleanly into cohesive clusters.
    """
    n = len(graph.account_ids)
    flagged_idx = np.where(risk_scores >= high_risk_threshold)[0]
    assigned: list[str | None] = [None] * n
    rings: list[dict[str, Any]] = []

    if len(flagged_idx) < min_ring_size:
        return assigned, rings

    sub_adj = graph.adj_undir_combined[flagged_idx][:, flagged_idx].tocsr()
    # Keep only strong coordination edges when isolating ring cores (removes lone camouflage bridges)
    sub_core = sub_adj.copy()
    sub_core.data = np.where(sub_core.data >= 0.72, sub_core.data, 0.0)
    sub_core.eliminate_zeros()
    n_comp, labels = connected_components(sub_core, directed=False)

    # Also fallback to original edge if a flagged node has no strong core edges
    raw_rings: list[tuple[float, list[int]]] = []
    for cid in range(n_comp):
        local_members = np.where(labels == cid)[0]
        if len(local_members) < min_ring_size:
            continue
        global_members = flagged_idx[local_members].tolist()
        if len(global_members) > max_ring_size:
            partitions = _split_large_component(
                global_members,
                sub_core[local_members][:, local_members],
                max_ring_size=max_ring_size,
                min_ring_size=min_ring_size,
            )
        else:
            partitions = [global_members]
        for members in partitions:
            if len(members) < min_ring_size:
                continue
            sub_dir = graph.adj_dir_count[members][:, members]
            sub_inf = graph.adj_infra[members][:, members]
            if sub_dir.nnz == 0 and sub_inf.nnz == 0:
                continue
            score_key = float(np.mean(risk_scores[members]) * np.log1p(len(members)))
            raw_rings.append((score_key, members))

    raw_rings.sort(key=lambda x: x[0], reverse=True)
    for r_num, (_, members) in enumerate(raw_rings, start=1):
        rid = f"DRING_{r_num:03d}"
        for idx in members:
            assigned[idx] = rid
        sub_dir = graph.adj_dir_count[members][:, members]
        sub_wt = graph.adj_dir_weight[members][:, members]
        sub_inf = graph.adj_infra[members][:, members]
        m_size = len(members)
        possible_edges = max(m_size * (m_size - 1), 1)
        rings.append(
            {
                "detected_ring_id": rid,
                "member_indices": members,
                "member_accounts": [graph.account_ids[i] for i in members],
                "size": m_size,
                "internal_tx_edges": int(sub_dir.nnz),
                "internal_infra_edges": int(sub_inf.nnz // 2),
                "internal_volume_usd": round(float(sub_wt.sum()), 2),
                "density": round(float(sub_dir.nnz / possible_edges), 3),
                "avg_risk_score": round(float(np.mean(risk_scores[members])), 2),
                "max_risk_score": round(float(np.max(risk_scores[members])), 2),
            }
        )
    return assigned, rings
