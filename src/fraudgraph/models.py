"""Graph ML models: Pure-NumPy/SciPy 2-layer GraphSAGE GNN, Bagged Ensemble, Risk Diffusion, and Baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _minmax_01(values: np.ndarray, low_q: float = 0.01, high_q: float = 0.99) -> np.ndarray:
    lo = float(np.quantile(values, low_q))
    hi = float(np.quantile(values, high_q))
    if hi - lo < 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


@dataclass
class GraphSAGEModel:
    """Two-layer inductive GraphSAGE Mean-Aggregator GNN in pure NumPy/SciPy.

    Layer 1: h^(1) = Dropout(ReLU([x || A_norm x] W1 + b1))
    Layer 2: z     = [h^(1) || A_norm h^(1)] W2 + b2,   p = sigmoid(z)

    Trained with class-imbalance-aware weighted binary cross-entropy (with optional
    label smoothing), L2 weight decay, gradient clipping, and Adam optimizer using
    exact analytical backpropagation.
    """

    in_dim: int
    hidden_dim: int = 32
    dropout: float = 0.20
    learning_rate: float = 0.02
    weight_decay: float = 0.005
    epochs: int = 180
    pos_weight_cap: float = 8.0
    label_smoothing: float = 0.02
    seed: int = 42

    w1: np.ndarray = field(init=False)
    b1: np.ndarray = field(init=False)
    w2: np.ndarray = field(init=False)
    b2: np.ndarray = field(init=False)
    loss_history: list[float] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / (2 * self.in_dim)), size=(2 * self.in_dim, self.hidden_dim))
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.w2 = rng.normal(0.0, np.sqrt(1.0 / (2 * self.hidden_dim)), size=(2 * self.hidden_dim, 1))
        self.b2 = np.zeros(1, dtype=np.float64)

    def _forward(
        self,
        x: np.ndarray,
        a_norm: sparse.csr_matrix,
        training: bool = False,
        drop_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        agg0 = a_norm @ x
        cat0 = np.hstack([x, agg0])
        z1 = cat0 @ self.w1 + self.b1
        h1_raw = np.maximum(0.0, z1)

        if training and self.dropout > 0.0:
            keep_prob = 1.0 - self.dropout
            if drop_mask is None:
                raise ValueError("drop_mask must be provided when training with dropout > 0")
            h1 = h1_raw * drop_mask / keep_prob
        else:
            keep_prob = 1.0
            h1 = h1_raw

        agg1 = a_norm @ h1
        cat1 = np.hstack([h1, agg1])
        logits = (cat1 @ self.w2 + self.b2).ravel()
        probs = _sigmoid(logits)
        cache = {
            "cat0": cat0,
            "z1": z1,
            "h1": h1,
            "cat1": cat1,
            "probs": probs,
            "drop_mask": drop_mask,
            "keep_prob": keep_prob,
        }
        return probs, cache

    def loss_and_grads(
        self,
        x: np.ndarray,
        a_norm: sparse.csr_matrix,
        y: np.ndarray,
        train_mask: np.ndarray,
        pos_weight: float = 1.0,
        drop_mask: np.ndarray | None = None,
        label_smoothing: float = 0.0,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Compute weighted BCE + L2 loss and exact analytical gradients."""
        training = drop_mask is not None and self.dropout > 0.0
        probs, cache = self._forward(x, a_norm, training=training, drop_mask=drop_mask)

        mask_f = train_mask.astype(np.float64)
        denom = max(float(mask_f.sum()), 1.0)
        y_raw = y.astype(np.float64)
        y_f = y_raw * (1.0 - label_smoothing) + 0.5 * label_smoothing
        sample_w = np.where(y_raw > 0.5, pos_weight, 1.0) * mask_f

        p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
        bce = -(y_f * np.log(p_clip) + (1.0 - y_f) * np.log(1.0 - p_clip))
        reg = 0.5 * self.weight_decay * (np.sum(self.w1 * self.w1) + np.sum(self.w2 * self.w2))
        loss = float(np.sum(sample_w * bce) / denom + reg)

        dlogits = (sample_w * (probs - y_f) / denom).reshape(-1, 1)
        gw2 = cache["cat1"].T @ dlogits + self.weight_decay * self.w2
        gb2 = dlogits.sum(axis=0)

        dcat1 = dlogits @ self.w2.T
        dh1_self = dcat1[:, : self.hidden_dim]
        dh1_agg = dcat1[:, self.hidden_dim :]
        dh1 = dh1_self + (a_norm.T @ dh1_agg)

        if training:
            dh1 = dh1 * cache["drop_mask"] / cache["keep_prob"]

        dz1 = dh1 * (cache["z1"] > 0.0).astype(np.float64)
        gw1 = cache["cat0"].T @ dz1 + self.weight_decay * self.w1
        gb1 = dz1.sum(axis=0)

        return loss, {"w1": gw1, "b1": gb1, "w2": gw2, "b2": gb2}

    def fit(
        self,
        x: np.ndarray,
        a_norm: sparse.csr_matrix,
        y: np.ndarray,
        train_mask: np.ndarray | None = None,
    ) -> "GraphSAGEModel":
        """Train GraphSAGE end-to-end with Adam and cosine LR decay."""
        if train_mask is None:
            train_mask = np.ones(len(y), dtype=bool)
        n_pos = float(y[train_mask].sum())
        n_neg = float(train_mask.sum() - n_pos)
        pos_weight = float(np.clip(n_neg / max(n_pos, 1.0), 1.0, self.pos_weight_cap))

        rng = np.random.default_rng(self.seed + 17)
        params = {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2}
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self.loss_history = []

        for epoch in range(1, self.epochs + 1):
            drop_mask = (
                (rng.random((x.shape[0], self.hidden_dim)) >= self.dropout).astype(np.float64)
                if self.dropout > 0.0
                else None
            )
            loss, grads = self.loss_and_grads(
                x=x,
                a_norm=a_norm,
                y=y,
                train_mask=train_mask,
                pos_weight=pos_weight,
                drop_mask=drop_mask,
                label_smoothing=self.label_smoothing,
            )
            self.loss_history.append(loss)

            lr_t = self.learning_rate * (0.20 + 0.80 * 0.5 * (1.0 + np.cos(np.pi * epoch / self.epochs)))
            for name in ("w1", "b1", "w2", "b2"):
                g = np.clip(grads[name], -5.0, 5.0)
                m[name] = beta1 * m[name] + (1.0 - beta1) * g
                v[name] = beta2 * v[name] + (1.0 - beta2) * (g * g)
                m_hat = m[name] / (1.0 - beta1**epoch)
                v_hat = v[name] / (1.0 - beta2**epoch)
                params[name] -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

        return self

    def predict_proba(self, x: np.ndarray, a_norm: sparse.csr_matrix) -> np.ndarray:
        """Inductive inference on any normalized feature matrix and graph snapshot."""
        probs, _ = self._forward(x, a_norm, training=False)
        return probs


class GraphSAGEEnsemble:
    """Multi-seed bagged GraphSAGE ensemble for lower variance on imbalanced graphs."""

    def __init__(self, n_models: int = 3, **kwargs: Any) -> None:
        self.base_seed = int(kwargs.pop("seed", 42))
        self.n_models = max(1, int(n_models))
        self.kwargs = kwargs
        self.models: list[GraphSAGEModel] = []
        self.loss_history: list[float] = []

    def fit(
        self,
        x: np.ndarray,
        a_norm: sparse.csr_matrix,
        y: np.ndarray,
        train_mask: np.ndarray | None = None,
    ) -> "GraphSAGEEnsemble":
        self.models = []
        histories = []
        for idx in range(self.n_models):
            model = GraphSAGEModel(seed=self.base_seed + idx * 101, **self.kwargs)
            model.fit(x, a_norm, y, train_mask=train_mask)
            self.models.append(model)
            histories.append(model.loss_history)
        self.loss_history = np.mean(np.array(histories), axis=0).tolist()
        return self

    def predict_proba(self, x: np.ndarray, a_norm: sparse.csr_matrix) -> np.ndarray:
        preds = [m.predict_proba(x, a_norm) for m in self.models]
        return np.mean(np.vstack(preds), axis=0)


def graph_risk_diffusion(
    seed_scores: np.ndarray,
    a_norm: sparse.csr_matrix,
    alpha: float = 0.35,
    steps: int = 3,
) -> np.ndarray:
    """Diffuse calibrated node risk scores smoothly along strong graph edges (label propagation)."""
    r = np.asarray(seed_scores, dtype=np.float64).copy()
    base = r.copy()
    for _ in range(max(1, steps)):
        r = (1.0 - alpha) * base + alpha * (a_norm @ r)
    return np.clip(r, 0.0, 1.0)


class UnsupervisedGraphAnomalyDetector:
    """Combines Isolation Forest, Local Outlier Factor, and robust MAD-z norm on graph features."""

    def __init__(self, n_estimators: int = 250, contamination: float = 0.08, n_neighbors: int = 25, seed: int = 42):
        self.scaler = RobustScaler()
        self.iso = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=seed,
            n_jobs=1,
        )
        self.lof = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True, contamination=contamination)
        self._med: np.ndarray | None = None
        self._mad: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "UnsupervisedGraphAnomalyDetector":
        xs = np.clip(self.scaler.fit_transform(x), -10.0, 10.0)
        self.iso.fit(xs)
        self.lof.fit(xs)
        self._med = np.median(xs, axis=0)
        self._mad = np.maximum(np.median(np.abs(xs - self._med), axis=0), 1e-6)
        return self

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        """Return calibrated unsupervised anomaly scores in [0, 1] (higher = more anomalous)."""
        xs = np.clip(self.scaler.transform(x), -10.0, 10.0)
        iso_raw = -self.iso.score_samples(xs)
        lof_raw = -self.lof.score_samples(xs)
        z = np.clip(np.abs(xs - self._med) / (1.4826 * self._mad), 0.0, 8.0)
        mad_raw = np.sqrt(np.mean(z * z, axis=1))
        combined = 0.45 * _minmax_01(iso_raw) + 0.30 * _minmax_01(lof_raw) + 0.25 * _minmax_01(mad_raw)
        return np.clip(combined, 0.0, 1.0)


def fit_tabular_logreg(x_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> tuple[RobustScaler, LogisticRegression]:
    """Fit class-balanced L2 Logistic Regression baseline on SQL/behavioral features only."""
    scaler = RobustScaler()
    xs = np.clip(scaler.fit_transform(x_train), -10.0, 10.0)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=seed)
    clf.fit(xs, y_train)
    return scaler, clf


def fit_gbdt(x_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> HistGradientBoostingClassifier:
    """Fit class-weighted HistGradientBoosting classifier."""
    pos = max(float(y_train.sum()), 1.0)
    neg = float(len(y_train) - pos)
    pos_w = min(neg / pos, 10.0)
    sample_weight = np.where(y_train > 0.5, pos_w, 1.0)
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_depth=5,
        min_samples_leaf=16,
        l2_regularization=2.0,
        random_state=seed,
    )
    clf.fit(x_train, y_train, sample_weight=sample_weight)
    return clf
