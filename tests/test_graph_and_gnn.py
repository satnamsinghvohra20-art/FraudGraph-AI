"""Unit tests for sparse graph algorithms, spectral embeddings, GraphSAGE GNN, and gradient verification."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fraudgraph.graph_engine import (
    FinancialGraph,
    compute_local_clustering,
    compute_pagerank,
    compute_ppmi_embeddings,
    detect_coordinated_rings,
    detect_directed_cycles,
)
from fraudgraph.models import GraphSAGEEnsemble, GraphSAGEModel, UnsupervisedGraphAnomalyDetector, graph_risk_diffusion


class TestGraphAndGNN(unittest.TestCase):
    def test_pagerank_sums_to_one_with_dangling(self) -> None:
        # 0 -> 1 -> 2, node 2 is dangling
        adj = sparse.csr_matrix([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.float64)
        pr = compute_pagerank(adj)
        self.assertAlmostEqual(float(pr.sum()), 1.0, places=6)
        self.assertGreater(pr[2], pr[0])

    def test_cycle_detection_finds_planted_four_cycle(self) -> None:
        # 0 -> 1 -> 2 -> 3 -> 0 plus tail 3 -> 4
        rows = [0, 1, 2, 3, 3]
        cols = [1, 2, 3, 0, 4]
        adj = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(5, 5))
        ids = [f"A{i}" for i in range(5)]
        cycles = detect_directed_cycles(adj, ids, min_length=3, max_length=5)
        self.assertEqual(len(cycles), 1)
        self.assertEqual(cycles[0], ("A0", "A1", "A2", "A3"))

    def test_local_clustering_triangle_vs_star(self) -> None:
        # Triangle (0,1,2) plus leaf 3 connected only to 0
        adj = sparse.csr_matrix(
            [
                [0, 1, 1, 1],
                [1, 0, 1, 0],
                [1, 1, 0, 0],
                [1, 0, 0, 0],
            ],
            dtype=np.float64,
        )
        cc = compute_local_clustering(adj)
        self.assertAlmostEqual(cc[1], 1.0, places=6)
        self.assertAlmostEqual(cc[2], 1.0, places=6)
        self.assertAlmostEqual(cc[0], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(cc[3], 0.0, places=6)

    def test_ppmi_embeddings_shape_and_finite(self) -> None:
        rng = np.random.default_rng(0)
        mat = (rng.random((20, 20)) < 0.25).astype(np.float64)
        mat = np.triu(mat, 1)
        adj = sparse.csr_matrix(mat + mat.T)
        emb = compute_ppmi_embeddings(adj, dim=8, window=2, seed=42)
        self.assertEqual(emb.shape, (20, 8))
        self.assertTrue(np.isfinite(emb).all())

    def test_graphsage_analytical_vs_numerical_gradients(self) -> None:
        """Exact central finite-difference verification of GraphSAGE backpropagation."""
        rng = np.random.default_rng(7)
        n, d_in = 8, 5
        x = rng.normal(0.0, 1.0, size=(n, d_in))
        adj = sparse.csr_matrix(
            [
                [0, 1, 1, 0, 0, 0, 0, 0],
                [1, 0, 1, 0, 0, 0, 0, 0],
                [1, 1, 0, 1, 0, 0, 0, 0],
                [0, 0, 1, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 1, 1, 0],
                [0, 0, 0, 0, 1, 0, 1, 0],
                [0, 0, 0, 0, 1, 1, 0, 1],
                [0, 0, 0, 0, 0, 0, 1, 0],
            ],
            dtype=np.float64,
        )
        row_sums = np.asarray(adj.sum(axis=1)).ravel()
        a_norm = sparse.diags(1.0 / row_sums, format="csr") @ adj
        y = np.array([1, 1, 1, 0, 0, 0, 0, 1], dtype=int)
        mask = np.ones(n, dtype=bool)

        model = GraphSAGEModel(in_dim=d_in, hidden_dim=6, dropout=0.0, weight_decay=0.01, seed=11)
        _, grads = model.loss_and_grads(x, a_norm, y, mask, pos_weight=2.0, drop_mask=None)

        eps = 1e-6
        for name in ("w1", "b1", "w2", "b2"):
            param = getattr(model, name)
            grad = grads[name]
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(param[idx])
                param[idx] = orig + eps
                lp, _ = model.loss_and_grads(x, a_norm, y, mask, pos_weight=2.0, drop_mask=None)
                param[idx] = orig - eps
                lm, _ = model.loss_and_grads(x, a_norm, y, mask, pos_weight=2.0, drop_mask=None)
                param[idx] = orig
                num_g = (lp - lm) / (2.0 * eps)
                self.assertAlmostEqual(
                    float(grad[idx]),
                    float(num_g),
                    places=5,
                    msg=f"Gradient mismatch at {name}{idx}: analytical={grad[idx]}, numeric={num_g}",
                )
                it.iternext()

    def test_graphsage_training_reduces_loss_and_separates_clusters(self) -> None:
        rng = np.random.default_rng(42)
        n = 40
        x = np.vstack([rng.normal(1.8, 0.4, (10, 4)), rng.normal(-0.8, 0.5, (30, 4))])
        y = np.array([1] * 10 + [0] * 30, dtype=int)
        # Clique among fraud nodes + sparse background edges
        mat = np.zeros((n, n), dtype=np.float64)
        mat[:10, :10] = 1.0
        for i in range(10, n):
            mat[i, (i + 1) % n] = 1.0
            mat[(i + 1) % n, i] = 1.0
        np.fill_diagonal(mat, 0.0)
        adj = sparse.csr_matrix(mat)
        row_sums = np.asarray(adj.sum(axis=1)).ravel()
        a_norm = sparse.diags(1.0 / np.maximum(row_sums, 1e-12), format="csr") @ adj

        model = GraphSAGEModel(in_dim=4, hidden_dim=12, dropout=0.1, epochs=80, learning_rate=0.05, seed=42)
        model.fit(x, a_norm, y)
        self.assertLess(model.loss_history[-1], model.loss_history[0])
        preds = model.predict_proba(x, a_norm)
        self.assertGreater(float(preds[:10].mean()), float(preds[10:].mean()) + 0.5)

    def test_unsupervised_detector_flags_outlier(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.normal(0.0, 1.0, size=(80, 6))
        x[0] = np.array([8.0, -7.5, 9.0, 6.5, 8.2, -6.0])
        det = UnsupervisedGraphAnomalyDetector(n_estimators=80, contamination=0.05, n_neighbors=12, seed=3)
        det.fit(x)
        scores = det.score_samples(x)
        self.assertGreater(scores[0], float(np.quantile(scores[1:], 0.95)))

    def test_ring_detection_isolates_high_risk_component(self) -> None:
        ids = [f"A{i}" for i in range(6)]
        mat = np.zeros((6, 6), dtype=np.float64)
        # Connected triangle 0-1-2
        for u, v in ((0, 1), (1, 2), (2, 0)):
            mat[u, v] = mat[v, u] = 1.0
        adj = sparse.csr_matrix(mat)
        g = FinancialGraph(
            account_ids=ids,
            id_to_idx={a: i for i, a in enumerate(ids)},
            adj_dir_count=adj,
            adj_dir_weight=adj * 1000.0,
            adj_undir_tx=adj,
            adj_undir_combined=adj,
            adj_infra=sparse.csr_matrix((6, 6)),
            adj_norm_sage=adj,
            detected_cycles=[],
        )
        scores = np.array([85.0, 82.0, 79.0, 12.0, 15.0, 10.0])
        assigned, rings = detect_coordinated_rings(g, scores, high_risk_threshold=50.0, min_ring_size=3)
        self.assertEqual(len(rings), 1)
        self.assertEqual(rings[0]["size"], 3)
        self.assertEqual(assigned[:3], ["DRING_001"] * 3)
        self.assertEqual(assigned[3:], [None] * 3)

    def test_graphsage_ensemble_and_risk_diffusion(self) -> None:
        rng = np.random.default_rng(19)
        n = 30
        x = np.vstack([rng.normal(1.5, 0.3, (8, 4)), rng.normal(-0.7, 0.4, (22, 4))])
        y = np.array([1] * 8 + [0] * 22, dtype=int)
        mat = np.zeros((n, n), dtype=np.float64)
        mat[:8, :8] = 1.0
        for i in range(8, n):
            mat[i, (i + 1) % n] = mat[(i + 1) % n, i] = 1.0
        np.fill_diagonal(mat, 0.0)
        adj = sparse.csr_matrix(mat)
        row_sums = np.asarray(adj.sum(axis=1)).ravel()
        a_norm = sparse.diags(1.0 / np.maximum(row_sums, 1e-12), format="csr") @ adj

        ens = GraphSAGEEnsemble(n_models=2, in_dim=4, hidden_dim=8, epochs=50, learning_rate=0.04, seed=19)
        ens.fit(x, a_norm, y)
        p = ens.predict_proba(x, a_norm)
        self.assertEqual(p.shape, (n,))
        self.assertGreater(float(p[:8].mean()), float(p[8:].mean()) + 0.35)

        diff = graph_risk_diffusion(np.array([1.0] + [0.0] * (n - 1)), a_norm, alpha=0.4, steps=2)
        self.assertGreater(diff[1], 0.0)
        self.assertTrue(np.all((diff >= 0.0) & (diff <= 1.0)))


if __name__ == "__main__":
    unittest.main()
