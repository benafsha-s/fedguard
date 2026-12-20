"""Local institution node: trains on private data, exports weights only.

What a node holds   : its private CSV (incl. ``customer_id`` / ``pan_masked``).
What a node exports : ``{"node_id", "num_samples", "weights", "bias"}`` - nothing else.

The PII columns are dropped the moment the CSV is read; only the numeric feature
matrix and labels are kept in memory, so no code path after loading can even
reference a customer identifier.

Optional differential privacy (Gaussian mechanism on the model *update*):

    delta   = trained_params - received_global_params
    delta  <- delta * min(1, clip_norm / ||delta||_2)          # bound sensitivity
    delta  <- delta + N(0, (noise_multiplier * clip_norm)^2 I) # Gaussian noise
    export  = received_global_params + delta

This is a lightweight, DP-FedAvg-style mechanism. It does NOT implement a formal
(epsilon, delta) accountant across rounds - see the README for the caveat.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .data_gen import FEATURE_COLUMNS, PII_COLUMNS, load_dataset, split_xy
from .model import LogisticRegressionNP

Payload = Dict[str, Any]


@dataclass(frozen=True)
class DPConfig:
    """Gaussian-noise differential-privacy settings for exported weights."""

    enabled: bool = False
    clip_norm: float = 2.0
    noise_multiplier: float = 0.05

    def __post_init__(self) -> None:
        if self.clip_norm <= 0:
            raise ValueError("clip_norm must be positive")
        if self.noise_multiplier < 0:
            raise ValueError("noise_multiplier must be non-negative")


def apply_dp(
    base: np.ndarray, trained: np.ndarray, dp: DPConfig, rng: np.random.Generator
) -> np.ndarray:
    """Clip the update ``trained - base`` to ``clip_norm`` and add Gaussian noise."""
    if not dp.enabled:
        return trained
    delta = trained - base
    norm = float(np.linalg.norm(delta))
    if norm > dp.clip_norm:
        delta = delta * (dp.clip_norm / norm)
    noise = rng.normal(0.0, dp.noise_multiplier * dp.clip_norm, size=delta.shape)
    return base + delta + noise


def payload_to_json(payload: Payload) -> str:
    """Compact JSON serialisation used on the wire."""
    return json.dumps(payload, separators=(",", ":"))


class LocalNode:
    """One institution. Raw data never leaves this object."""

    def __init__(
        self,
        node_id: str,
        csv_path: Path | str,
        dp: Optional[DPConfig] = None,
        seed: int = 0,
        **model_kwargs: Any,
    ) -> None:
        self.node_id = node_id
        self.dp = dp or DPConfig(enabled=False)
        self._seed = int(seed)
        self._model_kwargs = model_kwargs

        df = load_dataset(csv_path)
        self.pii_columns_dropped = tuple(c for c in PII_COLUMNS if c in df.columns)
        self._X, self._y = split_xy(df)  # PII is never copied into X / y
        del df

        self.n_features = len(FEATURE_COLUMNS)
        self._fed_model = LogisticRegressionNP(self.n_features, seed=self._seed, **model_kwargs)
        self._dp_rng = np.random.default_rng([self._seed, 7919])

    # ------------------------------------------------------------------ info
    @property
    def num_samples(self) -> int:
        return int(self._X.shape[0])

    @property
    def num_positives(self) -> int:
        return int(self._y.sum())

    # --------------------------------------------------------------- siloed
    def fit_siloed(self, epochs: int) -> LogisticRegressionNP:
        """Baseline: train ONLY on local data, never collaborating."""
        model = LogisticRegressionNP(self.n_features, seed=self._seed + 1000, **self._model_kwargs)
        return model.fit(self._X, self._y, epochs=epochs)

    # ------------------------------------------------------------ federated
    def local_update(
        self,
        global_weights: Optional[np.ndarray] = None,
        global_bias: float = 0.0,
        epochs: int = 3,
    ) -> Payload:
        """Start from the global model, train locally, return a weights-only payload."""
        base_w = (
            np.zeros(self.n_features)
            if global_weights is None
            else np.asarray(global_weights, dtype=float).copy()
        )
        base = np.concatenate([base_w, [float(global_bias)]])

        self._fed_model.set_params(base_w, global_bias)
        self._fed_model.fit(self._X, self._y, epochs=epochs)
        w, b = self._fed_model.get_params()
        trained = np.concatenate([w, [b]])

        exported = apply_dp(base, trained, self.dp, self._dp_rng)
        return {
            "node_id": self.node_id,
            "num_samples": self.num_samples,
            "weights": [float(x) for x in exported[:-1]],
            "bias": float(exported[-1]),
        }

    @staticmethod
    def write_payload(payload: Payload, path: Path | str) -> Path:
        """Write a payload JSON file (this file is the only thing that is 'sent')."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload_to_json(payload), encoding="utf-8")
        return path
