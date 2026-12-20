"""Non-IID synthetic data generator for FedGuard.

Three institutions share ONE feature schema (horizontal federated learning) but
each one only ever *observes* ONE risk typology in its labels:

    bank_a    -> smurfing            (high velocity, structured / fragmented amounts)
    bank_b    -> cross-bank mule hops (pass-through, short dwell, many bank hops)
    lender_c  -> thin-file defaults   (short history, missed payments, high leverage)

``global_test`` is a held-out, mixed, cross-institution evaluation set that
contains all three typologies. It is used for evaluation only - no node and no
server ever trains on it.

Every local CSV also carries synthetic PII columns (``customer_id`` and
``pan_masked``). These exist so the pipeline can PROVE they never leave the node:
the node drops them before building its feature matrix and the server-side
auditor rejects any payload that contains them.

Feature scaling uses fixed, public "domain baselines" (``DOMAIN_CENTER`` /
``DOMAIN_SCALE``) instead of statistics computed from any node's data, so
standardisation itself cannot leak anything.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
PII_COLUMNS: Tuple[str, ...] = ("customer_id", "pan_masked")
LABEL_COLUMN = "is_risky"
PATTERN_COLUMN = "risk_pattern"

NORMAL = "normal"
SMURFING = "smurfing"
MULE_HOP = "mule_hop"
THIN_FILE = "thin_file_default"
RISK_PATTERNS: Tuple[str, ...] = (SMURFING, MULE_HOP, THIN_FILE)

NODE_IDS: Tuple[str, ...] = ("bank_a", "bank_b", "lender_c")
GLOBAL_TEST_ID = "global_test"
NODE_PATTERN: Dict[str, str] = {
    "bank_a": SMURFING,
    "bank_b": MULE_HOP,
    "lender_c": THIN_FILE,
}

_ID_PREFIX = {"bank_a": "A", "bank_b": "B", "lender_c": "C", GLOBAL_TEST_ID: "T"}
_STREAM_ID = {"bank_a": 1, "bank_b": 2, "lender_c": 3, GLOBAL_TEST_ID: 99}

# Severity ranges (0 = looks normal, 1 = fully typical of the risk pattern).
_RISK_SEVERITY = (0.80, 1.60)
_HARD_NEGATIVE_SEVERITY = (0.20, 0.60)


@dataclass(frozen=True)
class FeatureSpec:
    """Distribution of one behavioural feature for normal vs. risky customers."""

    name: str
    domain: str  # which risk typology this feature carries signal for
    normal_mean: float
    risk_mean: float
    sd: float
    lo: float
    hi: float
    integer: bool = False


FEATURE_SPECS: Tuple[FeatureSpec, ...] = (
    # --- smurfing: what a retail bank sees in transaction streams --------------
    FeatureSpec("txn_velocity_24h", SMURFING, 8.0, 16.0, 5.0, 0, 200, True),
    FeatureSpec("pct_below_reporting_threshold", SMURFING, 0.08, 0.18, 0.06, 0, 1),
    FeatureSpec("amount_cv", SMURFING, 1.20, 0.60, 0.40, 0.01, 5),
    FeatureSpec("night_txn_share", SMURFING, 0.10, 0.22, 0.08, 0, 1),
    # --- mule hops: what a bank sees when funds are rapidly passed through -----
    FeatureSpec("pass_through_ratio", MULE_HOP, 0.35, 0.65, 0.20, 0, 1.5),
    FeatureSpec("cross_bank_hops_72h", MULE_HOP, 1.0, 2.5, 0.9, 0, 12, True),
    FeatureSpec("avg_dwell_time_hours", MULE_HOP, 96.0, 30.0, 50.0, 0.1, 720),
    FeatureSpec("new_beneficiary_share", MULE_HOP, 0.12, 0.28, 0.10, 0, 1),
    # --- thin-file default: what a lender sees in repayment behaviour ----------
    FeatureSpec("credit_history_months", THIN_FILE, 60.0, 15.0, 30.0, 0, 360, True),
    FeatureSpec("missed_payments_12m", THIN_FILE, 0.5, 1.8, 0.8, 0, 12, True),
    FeatureSpec("credit_utilization", THIN_FILE, 0.30, 0.58, 0.18, 0, 1.5),
    FeatureSpec("debt_to_income", THIN_FILE, 0.28, 0.50, 0.14, 0, 2),
)

FEATURE_COLUMNS: Tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS)
N_FEATURES: int = len(FEATURE_COLUMNS)

# Fixed, public domain baselines used for standardisation (NOT learned from data).
DOMAIN_CENTER = np.array([s.normal_mean for s in FEATURE_SPECS], dtype=float)
DOMAIN_SCALE = np.array([s.sd for s in FEATURE_SPECS], dtype=float)


# --------------------------------------------------------------------------- #
# Row generation
# --------------------------------------------------------------------------- #
def _draw_features(
    rng: np.random.Generator, patterns: np.ndarray, hard_neg_domain: np.ndarray
) -> pd.DataFrame:
    """Draw the feature matrix for rows labelled with ``patterns``.

    Risky rows get a per-customer *severity* that shifts the features of their
    own typology toward the risky mean. "Hard negatives" are normal customers
    (e.g. a busy merchant) that look partially risky in one domain, which keeps
    the problem from being trivially separable.
    """
    n = len(patterns)
    risk_sev = rng.uniform(*_RISK_SEVERITY, size=n)
    hard_sev = rng.uniform(*_HARD_NEGATIVE_SEVERITY, size=n)

    cols = {}
    for spec in FEATURE_SPECS:
        severity = np.where(
            patterns == spec.domain,
            risk_sev,
            np.where(hard_neg_domain == spec.domain, hard_sev, 0.0),
        )
        mean = spec.normal_mean + severity * (spec.risk_mean - spec.normal_mean)
        values = np.clip(rng.normal(mean, spec.sd), spec.lo, spec.hi)
        cols[spec.name] = np.rint(values) if spec.integer else values
    return pd.DataFrame(cols)


def _make_pan_masked(rng: np.random.Generator, n: int) -> np.ndarray:
    """Synthetic masked PAN, e.g. ``QWXRT****K`` (5 letters, 4 masked digits, 1 letter)."""
    letters = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    head = letters[rng.integers(0, 26, size=(n, 5))]
    tail = letters[rng.integers(0, 26, size=n)]
    return np.array(["".join(h) + "****" + t for h, t in zip(head, tail)])


def _build_frame(
    rng: np.random.Generator,
    dataset_id: str,
    patterns: np.ndarray,
    hard_neg_domain: np.ndarray,
) -> pd.DataFrame:
    order = rng.permutation(len(patterns))
    patterns = patterns[order]
    hard_neg_domain = hard_neg_domain[order]

    feats = _draw_features(rng, patterns, hard_neg_domain)
    n = len(patterns)
    prefix = _ID_PREFIX[dataset_id]
    frame = pd.DataFrame(
        {
            "customer_id": [f"CUST-{prefix}{i:06d}" for i in range(n)],
            "pan_masked": _make_pan_masked(rng, n),
        }
    )
    frame = pd.concat([frame, feats], axis=1)
    frame[PATTERN_COLUMN] = patterns
    frame[LABEL_COLUMN] = (patterns != NORMAL).astype(int)
    return frame


def _hard_negatives(
    rng: np.random.Generator,
    patterns: np.ndarray,
    allowed_domains: Tuple[str, ...],
    rate: float,
) -> np.ndarray:
    """Pick which normal rows are 'hard negatives' and in which domain."""
    out = np.full(len(patterns), "", dtype=object)
    is_normal = patterns == NORMAL
    chosen = is_normal & (rng.random(len(patterns)) < rate)
    out[chosen] = rng.choice(np.array(allowed_domains, dtype=object), size=int(chosen.sum()))
    return out


def generate_node_dataset(
    node_id: str,
    n_rows: int = 2500,
    positive_rate: float = 0.12,
    seed: int = 42,
    hard_negative_rate: float = 0.08,
) -> pd.DataFrame:
    """Local dataset for one institution: normal customers + ONE risk typology."""
    if node_id not in NODE_PATTERN:
        raise ValueError(f"unknown node_id {node_id!r}; expected one of {NODE_IDS}")
    rng = np.random.default_rng([seed, _STREAM_ID[node_id]])
    n_pos = int(round(n_rows * positive_rate))
    patterns = np.array([NODE_PATTERN[node_id]] * n_pos + [NORMAL] * (n_rows - n_pos), dtype=object)
    # A node can only see hard negatives in the behaviours it actually observes.
    hard = _hard_negatives(rng, patterns, (NODE_PATTERN[node_id],), hard_negative_rate)
    return _build_frame(rng, node_id, patterns, hard)


def generate_global_test(
    n_rows: int = 4000,
    positive_rate: float = 0.24,
    seed: int = 42,
    hard_negative_rate: float = 0.08,
) -> pd.DataFrame:
    """Mixed cross-institution evaluation set containing all three typologies."""
    rng = np.random.default_rng([seed, _STREAM_ID[GLOBAL_TEST_ID]])
    n_pos_each = int(round(n_rows * positive_rate / len(RISK_PATTERNS)))
    n_normal = n_rows - n_pos_each * len(RISK_PATTERNS)
    patterns = np.array(
        [p for p in RISK_PATTERNS for _ in range(n_pos_each)] + [NORMAL] * n_normal,
        dtype=object,
    )
    hard = _hard_negatives(rng, patterns, RISK_PATTERNS, hard_negative_rate)
    return _build_frame(rng, GLOBAL_TEST_ID, patterns, hard)


def generate_all(
    data_dir: Path | str = "data",
    seed: int = 42,
    n_per_node: int = 2500,
    n_test: int = 4000,
    positive_rate: float = 0.12,
) -> Dict[str, Path]:
    """Write ``bank_a.csv``, ``bank_b.csv``, ``lender_c.csv`` and ``global_test.csv``."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for node_id in NODE_IDS:
        df = generate_node_dataset(node_id, n_per_node, positive_rate, seed)
        paths[node_id] = out_dir / f"{node_id}.csv"
        df.to_csv(paths[node_id], index=False, encoding="utf-8")
    test_df = generate_global_test(n_test, seed=seed)
    paths[GLOBAL_TEST_ID] = out_dir / f"{GLOBAL_TEST_ID}.csv"
    test_df.to_csv(paths[GLOBAL_TEST_ID], index=False, encoding="utf-8")
    return paths


# --------------------------------------------------------------------------- #
# Loading / feature extraction
# --------------------------------------------------------------------------- #
def load_dataset(path: Path | str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8")


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Standardised feature matrix. PII columns are never touched."""
    raw = df.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    return (raw - DOMAIN_CENTER) / DOMAIN_SCALE


def split_xy(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    return feature_matrix(df), df[LABEL_COLUMN].to_numpy(dtype=float)


def pii_values(df: pd.DataFrame) -> Tuple[str, ...]:
    """All PII cell values in a frame (used only by verification harnesses)."""
    vals = []
    for col in PII_COLUMNS:
        if col in df.columns:
            vals.extend(df[col].astype(str).tolist())
    return tuple(vals)


def describe(df: pd.DataFrame, name: Optional[str] = None) -> str:
    pos = int(df[LABEL_COLUMN].sum())
    pats = ", ".join(f"{k}={v}" for k, v in df[PATTERN_COLUMN].value_counts().items() if k != NORMAL)
    return f"{name or 'dataset'}: rows={len(df)} positives={pos} ({pats})"
