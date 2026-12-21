"""Rare-event metrics, probability calibration and value-aware alert policies.

At a 0.5-1% fraud rate, accuracy and a fixed 0.5 threshold are meaningless:

* ROC-AUC looks flattering because negatives dominate; PR-AUC (average
  precision) is reported next to it. A random scorer has PR-AUC ~= prevalence.
* Scores from models trained on rebalanced data are NOT probabilities. A Platt
  calibrator fitted on held-out data turns them into risk estimates ``p``.
* With calibrated ``p`` and the value ``V`` of the transaction under screening,
  the expected-cost rule is: raise an alert iff  p * V >= review_cost.
  High-value transactions are screened more aggressively, tiny ones are not
  worth an analyst's time. Net savings = value of caught fraud - review costs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .vfl_data import PATTERNS

LAKH = 100_000.0


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


# --------------------------------------------------------------------------- #
# Class-imbalance bookkeeping
# --------------------------------------------------------------------------- #
def class_balance(y: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    n_pos = int(y.sum())
    n = int(len(y))
    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n - n_pos,
        "prevalence": n_pos / n if n else float("nan"),
        "imbalance_ratio": (n - n_pos) / n_pos if n_pos else float("inf"),
    }


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Average precision. Baseline of a random scorer = prevalence."""
    y = np.asarray(y).astype(int)
    return float(average_precision_score(y, score)) if y.sum() > 0 else float("nan")


def false_positive_rate(y: np.ndarray, flags: np.ndarray) -> float:
    y, flags = np.asarray(y).astype(bool), np.asarray(flags).astype(bool)
    neg = ~y
    return float((flags & neg).sum() / neg.sum()) if neg.any() else float("nan")


def recall(y: np.ndarray, flags: np.ndarray) -> float:
    y, flags = np.asarray(y).astype(bool), np.asarray(flags).astype(bool)
    return float((flags & y).sum() / y.sum()) if y.any() else float("nan")


def precision(y: np.ndarray, flags: np.ndarray) -> float:
    y, flags = np.asarray(y).astype(bool), np.asarray(flags).astype(bool)
    return float((flags & y).sum() / flags.sum()) if flags.any() else 0.0


def threshold_at_fpr(score: np.ndarray, y: np.ndarray, fpr: float) -> float:
    """Score threshold that flags ``fpr`` of the negatives (strictly-greater-than rule)."""
    neg = np.asarray(score)[np.asarray(y).astype(int) == 0]
    return float(np.quantile(neg, 1.0 - fpr))


def recall_at_fpr(score: np.ndarray, y: np.ndarray, fpr: float = 0.01) -> float:
    score, y = np.asarray(score), np.asarray(y).astype(int)
    thr = threshold_at_fpr(score, y, fpr)
    return float((score[y == 1] > thr).mean()) if y.sum() else float("nan")


def pattern_recall(flags_or_score: np.ndarray, patterns: np.ndarray, threshold: Optional[float] = None
                   ) -> Dict[str, float]:
    """Recall per fraud typology. Pass boolean flags, or scores plus a threshold."""
    x = np.asarray(flags_or_score)
    flagged = x.astype(bool) if threshold is None else x > threshold
    patterns = np.asarray(patterns)
    return {p: float(flagged[patterns == p].mean()) if (patterns == p).any() else float("nan")
            for p in PATTERNS}


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
class PlattCalibrator:
    """Logistic recalibration ``p = sigmoid(a * logit + b)`` fitted by damped Newton steps."""

    def __init__(self, l2: float = 1e-3) -> None:
        self.a, self.b, self.l2 = 1.0, 0.0, l2

    def _nll(self, theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        z = X @ theta
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * self.l2 * float(theta @ theta))

    def fit(self, logit: np.ndarray, y: np.ndarray, iters: int = 100) -> "PlattCalibrator":
        y = np.asarray(y, dtype=float)
        if y.sum() == 0 or y.sum() == len(y):
            raise ValueError("calibration needs both classes")
        X = np.column_stack([np.asarray(logit, dtype=float), np.ones(len(y))])
        theta = np.array([1.0, 0.0])
        for _ in range(iters):
            p = sigmoid(X @ theta)
            grad = X.T @ (p - y) + self.l2 * theta
            hess = (X * (p * (1 - p))[:, None]).T @ X + self.l2 * np.eye(2)
            step = np.linalg.solve(hess, grad)
            t, base = 1.0, self._nll(theta, X, y)
            while self._nll(theta - t * step, X, y) > base and t > 1e-6:
                t *= 0.5
            theta = theta - t * step
            if np.linalg.norm(t * step) < 1e-9:
                break
        self.a, self.b = float(theta[0]), float(theta[1])
        return self

    def predict_proba(self, logit: np.ndarray) -> np.ndarray:
        return sigmoid(self.a * np.asarray(logit, dtype=float) + self.b)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Mean |observed rate - mean predicted risk| over quantile bins, weighted by bin size."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(p)
    ece = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            ece += len(chunk) / len(y) * abs(y[chunk].mean() - p[chunk].mean())
    return float(ece)


# --------------------------------------------------------------------------- #
# Alert policies
# --------------------------------------------------------------------------- #
def fixed_threshold_flags(proba: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """The v1 policy."""
    return np.asarray(proba) >= threshold


def value_aware_flags(p: np.ndarray, value: np.ndarray, review_cost: float) -> np.ndarray:
    """Alert iff expected prevented loss p*V is at least the cost of reviewing the alert."""
    if review_cost <= 0:
        raise ValueError("review_cost must be positive")
    return np.asarray(p) * np.asarray(value) >= review_cost


def net_savings(y: np.ndarray, flags: np.ndarray, value: np.ndarray, review_cost: float) -> float:
    """Value of fraud caught minus the cost of reviewing every alert (INR)."""
    y, flags = np.asarray(y).astype(bool), np.asarray(flags).astype(bool)
    return float(np.asarray(value)[flags & y].sum() - review_cost * flags.sum())


@dataclass
class OperatingPoint:
    name: str
    policy: str
    roc_auc: float
    pr_auc: float
    fpr: float
    recall: float
    precision: float
    value_recall: float
    net_savings_inr: float
    recall_at_1pct_fpr: float
    alert_rate: float
    pattern_recall: Dict[str, float] = field(default_factory=dict)
    pattern_recall_at_1pct_fpr: Dict[str, float] = field(default_factory=dict)


def evaluate_operating_point(name: str, policy: str, y: np.ndarray, score: np.ndarray,
                             flags: np.ndarray, value: np.ndarray, patterns: np.ndarray,
                             review_cost: float, fpr_budget: float = 0.01) -> OperatingPoint:
    """Full rare-event report for one model under one alert policy."""
    y = np.asarray(y).astype(int)
    thr = threshold_at_fpr(score, y, fpr_budget)
    value = np.asarray(value)
    return OperatingPoint(
        name=name,
        policy=policy,
        roc_auc=roc_auc(y, score),
        pr_auc=pr_auc(y, score),
        fpr=false_positive_rate(y, flags),
        recall=recall(y, flags),
        precision=precision(y, flags),
        value_recall=float(value[(y == 1) & flags].sum() / value[y == 1].sum()) if y.sum() else float("nan"),
        net_savings_inr=net_savings(y, flags, value, review_cost),
        recall_at_1pct_fpr=recall_at_fpr(score, y, fpr_budget),
        alert_rate=float(np.mean(flags)),
        pattern_recall=pattern_recall(flags, patterns),
        pattern_recall_at_1pct_fpr=pattern_recall(score, patterns, threshold=thr),
    )
