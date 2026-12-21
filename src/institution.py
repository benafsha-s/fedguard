"""A v2 institution: holds ONE feature slice of its own customers, never shares rows.

Loaded from the institution's private CSV. ``customer_id`` is dropped on load
and the ``pan`` column is handed straight to the PSI party object, which only
ever exposes keyed-hash tokens. After construction the institution keeps just
its numeric slice, its labels and the screening value of each transaction.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .model import LogisticRegressionNP
from .psi import PSIParty
from .vfl_data import (LOCAL_LABEL, PII_COLUMNS, REGISTRY_LABEL, VALUE_COLUMN, party_features,
                       party_matrix)


def stratified_split(y: np.ndarray, fraction: float, rng: np.random.Generator):
    """Return (train_idx, holdout_idx); both classes appear in the holdout when possible."""
    y = np.asarray(y).astype(int)
    hold: List[np.ndarray] = []
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        hold.append(idx[: int(round(len(idx) * fraction))])
    holdout = np.sort(np.concatenate(hold))
    mask = np.ones(len(y), dtype=bool)
    mask[holdout] = False
    return np.flatnonzero(mask), holdout


class Institution:
    def __init__(self, name: str, csv_path: Path | str, master_key: bytes, seed: int = 0) -> None:
        df = pd.read_csv(csv_path, encoding="utf-8")
        self.name = name
        self.features = party_features(name)
        self.pii_columns_dropped = tuple(c for c in PII_COLUMNS if c in df.columns)
        self.psi = PSIParty(name, df["pan"].tolist(), master_key)  # PANs live only inside the PSI party
        self.X = party_matrix(df, name)
        self.y_local = df[LOCAL_LABEL].to_numpy(dtype=float)
        self.y_registry = df[REGISTRY_LABEL].to_numpy(dtype=float)
        self.value = df[VALUE_COLUMN].to_numpy(dtype=float)
        del df
        self._seed = int(seed)
        self.shared_rows: Optional[np.ndarray] = None
        self.train_rows: Optional[np.ndarray] = None
        self.cal_rows: Optional[np.ndarray] = None

    @property
    def n(self) -> int:
        return int(len(self.X))

    # -------------------------------------------------------------- PSI / splits
    def registry_tokens(self) -> List[str]:
        """Tokens (never IDs) of this institution's customers confirmed as fraud in the registry."""
        return self.psi.tokens_for_rows(np.flatnonzero(self.y_registry == 1))

    def set_alignment(self, shared_rows: np.ndarray) -> None:
        self.shared_rows = np.asarray(shared_rows, dtype=int)

    @property
    def local_only_rows(self) -> np.ndarray:
        if self.shared_rows is None:
            raise RuntimeError("run PSI first")
        mask = np.ones(self.n, dtype=bool)
        mask[self.shared_rows] = False
        return np.flatnonzero(mask)

    def prepare_splits(self, holdout_rows: np.ndarray, cal_fraction: float = 0.15) -> None:
        """Hold out the shared-validation rows, then carve a small calibration split."""
        rng = np.random.default_rng([self._seed, 5])
        keep = np.ones(self.n, dtype=bool)
        keep[np.asarray(holdout_rows, dtype=int)] = False
        rest = np.flatnonzero(keep)
        tr, cal = stratified_split(self.y_local[rest], cal_fraction, rng)
        self.train_rows, self.cal_rows = rest[tr], rest[cal]

    # ------------------------------------------------------------ local models
    def fit_specialist(self, epochs: int = 30) -> LogisticRegressionNP:
        """The v1-style local model: logistic regression on OWN slice, OWN-channel labels."""
        if self.train_rows is None:
            raise RuntimeError("call prepare_splits() first")
        model = LogisticRegressionNP(self.X.shape[1], seed=self._seed + 11)
        return model.fit(self.X[self.train_rows], self.y_local[self.train_rows], epochs=epochs)
