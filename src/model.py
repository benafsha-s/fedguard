"""Pure-NumPy L2-regularised logistic regression risk model.

A parametric model is what makes *true* Federated Averaging possible: every node
exports a real weight vector + bias, and the server can take a sample-weighted
mean of those parameters. (Tree ensembles such as Isolation Forest have no
parameter vector that can be averaged, which is why they are not used here.)

Objective minimised locally (``sw`` are optional class-balancing sample weights)::

    L(w, b) = sum_i sw_i * logloss_i / sum_i sw_i  +  (l2 / 2) * ||w||^2

The bias term is not regularised.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

DEFAULT_HPARAMS: Dict[str, object] = {
    "l2": 1e-3,
    "lr": 0.2,
    "batch_size": 128,
    "class_weight": "balanced",
}


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


class LogisticRegressionNP:
    """Mini-batch SGD logistic regression with warm-start and exportable parameters."""

    def __init__(
        self,
        n_features: int,
        l2: float = float(DEFAULT_HPARAMS["l2"]),
        lr: float = float(DEFAULT_HPARAMS["lr"]),
        batch_size: int = int(DEFAULT_HPARAMS["batch_size"]),
        class_weight: Optional[str] = DEFAULT_HPARAMS["class_weight"],  # type: ignore[assignment]
        seed: int = 0,
    ) -> None:
        if n_features <= 0:
            raise ValueError("n_features must be positive")
        if class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'")
        self.n_features = int(n_features)
        self.l2 = float(l2)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.class_weight = class_weight
        self.w = np.zeros(self.n_features, dtype=float)
        self.b = 0.0
        self._rng = np.random.default_rng(seed)
        self.loss_history_: list[float] = []

    # ------------------------------------------------------------------ params
    def get_params(self) -> Tuple[np.ndarray, float]:
        """Return copies of (weights, bias) - the ONLY thing a node ever exports."""
        return self.w.copy(), float(self.b)

    def set_params(self, weights: np.ndarray, bias: float) -> "LogisticRegressionNP":
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (self.n_features,):
            raise ValueError(f"expected weights of shape ({self.n_features},), got {weights.shape}")
        self.w = weights.copy()
        self.b = float(bias)
        return self

    # --------------------------------------------------------------- inference
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.w + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.decision_function(X))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    # ---------------------------------------------------------------- training
    def _sample_weights(self, y: np.ndarray) -> np.ndarray:
        if self.class_weight != "balanced":
            return np.ones_like(y, dtype=float)
        n = len(y)
        n_pos = float(y.sum())
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            return np.ones_like(y, dtype=float)
        return np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        p = np.clip(self.predict_proba(X), 1e-12, 1 - 1e-12)
        sw = self._sample_weights(y)
        ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        return float((sw * ll).sum() / sw.sum() + 0.5 * self.l2 * float(self.w @ self.w))

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 1) -> "LogisticRegressionNP":
        """Run ``epochs`` passes of mini-batch SGD, continuing from current params."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"X must have shape (n, {self.n_features}); got {X.shape}")
        if y.shape != (X.shape[0],):
            raise ValueError("y must be a 1-D array aligned with X")
        if X.shape[0] == 0:
            raise ValueError("cannot fit on an empty dataset")

        n = X.shape[0]
        sw = self._sample_weights(y)
        for _ in range(int(epochs)):
            order = self._rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start : start + self.batch_size]
                Xb, yb, swb = X[idx], y[idx], sw[idx]
                err = swb * (sigmoid(Xb @ self.w + self.b) - yb)
                denom = swb.sum()
                grad_w = Xb.T @ err / denom + self.l2 * self.w
                grad_b = err.sum() / denom
                self.w -= self.lr * grad_w
                self.b -= self.lr * grad_b
            self.loss_history_.append(self.loss(X, y))
        return self


def evaluate_model(
    model: LogisticRegressionNP, X: np.ndarray, y: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """ROC-AUC (threshold-free) plus Recall / Precision / F1 at ``threshold``."""
    proba = model.predict_proba(X)
    pred = (proba >= threshold).astype(int)
    y_int = np.asarray(y).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_int, proba)),
        "recall": float(recall_score(y_int, pred, zero_division=0)),
        "precision": float(precision_score(y_int, pred, zero_division=0)),
        "f1": float(f1_score(y_int, pred, zero_division=0)),
    }
