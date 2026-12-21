"""Vertically partitioned synthetic world for FedGuard v2.

v1 assumed every institution held the same columns. v2 does not:

    bank_a    holds transaction-velocity / structuring features   (5 columns)
    bank_b    holds cross-bank transfer / hop features            (5 columns)
    lender_c  holds repayment / thin-file credit features         (5 columns)

The same real person can be a customer of all three (a "shared" customer, the
only kind a joint model can use) or of exactly one (a "local-only" customer).
Institutions identify people with their own ``customer_id`` but share a
stable key (``pan``) that is only ever used locally for Private Set
Intersection. Fraud is rare (default 0.8%) and comes in four typologies:

    smurfing           visible only in bank_a's slice
    mule_hop           visible only in bank_b's slice
    thin_file_default  visible only in lender_c's slice
    layering           cross-institution: MODERATELY elevated activity in all
                       three slices at once. Single-slice "bursts" (busy
                       merchants, payment aggregators, stretched borrowers)
                       are far more common among normal customers and look
                       more extreme in any one slice, so an additive (linear)
                       model cannot isolate layering. A non-linear model that
                       sees all slices can.

Feature scaling uses fixed public domain baselines (never data-derived).
All text produced here is ASCII; money is in INR.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
PARTIES: Tuple[str, ...] = ("bank_a", "bank_b", "lender_c")
NORMAL = "normal"
SMURFING = "smurfing"
MULE_HOP = "mule_hop"
THIN_FILE = "thin_file_default"
LAYERING = "layering"
PATTERNS: Tuple[str, ...] = (SMURFING, MULE_HOP, THIN_FILE, LAYERING)
OWN_PATTERN: Dict[str, str] = {"bank_a": SMURFING, "bank_b": MULE_HOP, "lender_c": THIN_FILE}
PATTERN_SHARE: Dict[str, float] = {SMURFING: 0.27, MULE_HOP: 0.27, THIN_FILE: 0.27, LAYERING: 0.19}

PII_COLUMNS: Tuple[str, ...] = ("customer_id", "pan")
LOCAL_LABEL = "fraud_local"  # confirmed in the institution's OWN channel (own typology only)
REGISTRY_LABEL = "fraud_registry"  # confirmed fraud of ANY typology in the shared outcome registry
VALUE_COLUMN = "txn_value_inr"  # value of the transaction / exposure under screening
PATTERN_COLUMN = "pattern"  # ground truth, evaluation harness only
FRAUD_COLUMN = "is_fraud"  # ground truth, evaluation harness only

REALISTIC_FRAUD_RATE = (0.005, 0.010)

BURST_RATE = 0.03  # per slice: normal customers with extreme ACTIVITY but normal structure
MILD_RATE = 0.02  # per slice: normal customers mildly elevated everywhere
_ID_PREFIX = {"bank_a": "A", "bank_b": "B", "lender_c": "C", "test": "T"}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    party: str
    kind: str  # "activity" (busy-but-legit can raise it) or "structure" (distinctive of fraud)
    normal_mean: float
    risk_mean: float
    sd: float
    lo: float
    hi: float
    integer: bool = False
    drift_risk_mean: Optional[float] = None  # fraud mean after concept drift (smurfing / mule only)


FEATURE_SPECS: Tuple[FeatureSpec, ...] = (
    # ---- bank_a: velocity / structuring --------------------------------------
    FeatureSpec("txn_velocity_24h", "bank_a", "activity", 8.0, 15.0, 5.0, 0, 200, True, 9.0),
    FeatureSpec("pct_below_reporting_threshold", "bank_a", "structure", 0.08, 0.20, 0.06, 0, 1, False, 0.18),
    FeatureSpec("amount_cv", "bank_a", "structure", 1.20, 0.55, 0.40, 0.01, 5, False, 1.70),
    FeatureSpec("night_txn_share", "bank_a", "activity", 0.10, 0.22, 0.08, 0, 1, False, 0.10),
    FeatureSpec("distinct_payees_7d", "bank_a", "activity", 12.0, 26.0, 8.0, 0, 300, True, 14.0),
    # ---- bank_b: cross-bank transfer / hops ------------------------------------
    FeatureSpec("pass_through_ratio", "bank_b", "activity", 0.35, 0.65, 0.20, 0, 1.5, False, 0.50),
    FeatureSpec("cross_bank_hops_72h", "bank_b", "structure", 1.0, 2.5, 0.9, 0, 12, True, 3.6),
    FeatureSpec("avg_dwell_time_hours", "bank_b", "structure", 96.0, 30.0, 50.0, 0.1, 720, False, 160.0),
    FeatureSpec("new_beneficiary_share", "bank_b", "structure", 0.12, 0.28, 0.10, 0, 1, False, 0.30),
    FeatureSpec("inbound_sources_24h", "bank_b", "activity", 3.0, 7.0, 2.0, 0, 60, True, 4.5),
    # ---- lender_c: repayment / thin-file credit --------------------------------
    FeatureSpec("credit_history_months", "lender_c", "structure", 60.0, 15.0, 30.0, 0, 360, True),
    FeatureSpec("missed_payments_12m", "lender_c", "structure", 0.5, 1.8, 0.8, 0, 12, True),
    FeatureSpec("credit_utilization", "lender_c", "activity", 0.30, 0.58, 0.18, 0, 1.5),
    FeatureSpec("debt_to_income", "lender_c", "activity", 0.28, 0.50, 0.14, 0, 2),
    FeatureSpec("credit_enquiries_90d", "lender_c", "activity", 1.5, 4.0, 1.2, 0, 30, True),
)


def party_specs(party: str) -> Tuple[FeatureSpec, ...]:
    return tuple(s for s in FEATURE_SPECS if s.party == party)


def party_features(party: str) -> Tuple[str, ...]:
    return tuple(s.name for s in party_specs(party))


PARTY_DIMS: Dict[str, int] = {p: len(party_specs(p)) for p in PARTIES}
ALL_FEATURES: Tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS)

# Fixed, public standardisation constants (domain baselines, not learned from any node).
_CENTER = {p: np.array([s.normal_mean for s in party_specs(p)], dtype=float) for p in PARTIES}
_SCALE = {p: np.array([s.sd for s in party_specs(p)], dtype=float) for p in PARTIES}


def party_matrix(df: pd.DataFrame, party: str) -> np.ndarray:
    """Standardised feature matrix for one institution's slice."""
    raw = df.loc[:, list(party_features(party))].to_numpy(dtype=float)
    return (raw - _CENTER[party]) / _SCALE[party]


# --------------------------------------------------------------------------- #
# Population drawing
# --------------------------------------------------------------------------- #
LAYERING_ACTIVITY = (0.40, 0.70)  # moderate in EVERY slice (jointly rare, individually unremarkable)
DRIFT_PATTERNS = (SMURFING, MULE_HOP)


def _severities(
    rng: np.random.Generator, patterns: np.ndarray, burst_rate: float, mild_rate: float
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    n = len(patterns)
    act = {p: np.zeros(n) for p in PARTIES}
    stru = {p: np.zeros(n) for p in PARTIES}
    for party, pat in OWN_PATTERN.items():
        m = patterns == pat
        k = int(m.sum())
        act[party][m] = rng.uniform(0.6, 1.2, k)
        stru[party][m] = rng.uniform(0.8, 1.5, k)
    lay = patterns == LAYERING
    k = int(lay.sum())
    for party in PARTIES:
        act[party][lay] = rng.uniform(*LAYERING_ACTIVITY, k)
        stru[party][lay] = rng.uniform(0.0, 0.15, k)
    normal = patterns == NORMAL
    for party in PARTIES:
        burst = normal & (rng.random(n) < burst_rate)
        act[party][burst] = rng.uniform(1.0, 1.6, int(burst.sum()))
        mild = normal & ~burst & (rng.random(n) < mild_rate)
        v = rng.uniform(0.2, 0.5, int(mild.sum()))
        act[party][mild] = v
        stru[party][mild] = v
    return act, stru


def draw_population(
    rng: np.random.Generator,
    patterns: np.ndarray,
    regime: str = "baseline",
    burst_rate: float = BURST_RATE,
    mild_rate: float = MILD_RATE,
) -> Dict[str, pd.DataFrame]:
    """Draw every institution's feature slice for customers with the given patterns.

    ``regime="drifted"`` changes how smurfing and mule customers look (the
    attackers adapt): the model trained on the baseline regime degrades.
    """
    if regime not in ("baseline", "drifted"):
        raise ValueError("regime must be 'baseline' or 'drifted'")
    patterns = np.asarray(patterns, dtype=object)
    act, stru = _severities(rng, patterns, burst_rate, mild_rate)
    drift_mask = (
        np.isin(patterns, DRIFT_PATTERNS) if regime == "drifted" else np.zeros(len(patterns), bool)
    )
    out: Dict[str, pd.DataFrame] = {}
    for party in PARTIES:
        cols = {}
        for spec in party_specs(party):
            sev = act[party] if spec.kind == "activity" else stru[party]
            if spec.drift_risk_mean is not None:
                risk = np.where(drift_mask, spec.drift_risk_mean, spec.risk_mean)
            else:
                risk = spec.risk_mean
            mean = spec.normal_mean + sev * (risk - spec.normal_mean)
            vals = np.clip(rng.normal(mean, spec.sd), spec.lo, spec.hi)
            cols[spec.name] = np.rint(vals) if spec.integer else vals
        out[party] = pd.DataFrame(cols)
    return out


def draw_values(rng: np.random.Generator, is_fraud: np.ndarray) -> np.ndarray:
    """Heavy-tailed transaction value in INR; fraudulent exposures skew larger."""
    mu = np.log(20000.0) + 0.7 * np.asarray(is_fraud, dtype=float)
    return np.round(np.exp(rng.normal(mu, 1.0)), 2)


def pattern_array(
    rng: np.random.Generator, n: int, fraud_rate: float, shares: Mapping[str, float]
) -> np.ndarray:
    """Exact-count pattern labels (rare events are stratified, not Bernoulli)."""
    total = int(round(n * fraud_rate))
    counts = {p: int(round(total * s)) for p, s in shares.items()}
    pats = [p for p, c in counts.items() for _ in range(c)]
    arr = np.array(pats + [NORMAL] * (n - len(pats)), dtype=object)
    return arr[rng.permutation(n)]


def _make_pans(rng: np.random.Generator, n: int) -> np.ndarray:
    """Unique synthetic PANs of the form AAAAA9999A."""
    high = 26**5 * 10**4 * 26
    uniq = pd.unique(rng.integers(0, high, size=int(n * 1.05) + 32))
    while len(uniq) < n:
        uniq = pd.unique(np.concatenate([uniq, rng.integers(0, high, size=n)]))
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    out = []
    for x in uniq[:n].tolist():
        last, x = letters[x % 26], x // 26
        digits, head = x % 10000, x // 10000
        h = []
        for _ in range(5):
            h.append(letters[head % 26])
            head //= 26
        out.append("".join(reversed(h)) + f"{digits:04d}" + last)
    return np.array(out, dtype=object)


# --------------------------------------------------------------------------- #
# World
# --------------------------------------------------------------------------- #
@dataclass
class WorldConfig:
    seed: int = 42
    n_shared: int = 40000  # customers present at ALL three institutions (train+val side)
    n_local: int = 40000  # customers present at ONE institution only, per institution
    n_test: int = 60000  # held-out shared customers, evaluation harness only
    fraud_rate: float = 0.009

    def __post_init__(self) -> None:
        if not 0.0 < self.fraud_rate < 0.2:
            raise ValueError("fraud_rate must be in (0, 0.2)")
        if min(self.n_shared, self.n_local, self.n_test) < 100:
            raise ValueError("population sizes must be at least 100")


@dataclass
class VFLWorld:
    config: WorldConfig
    institutions: Dict[str, pd.DataFrame]  # what each institution holds (CSV-equivalent)
    eval_test: pd.DataFrame  # held-out shared customers, all slices + ground truth
    shared_truth: pd.DataFrame  # harness only: pan -> pattern for the shared train/val customers
    all_pans: np.ndarray = field(repr=False, default_factory=lambda: np.array([], dtype=object))


def generate_world(cfg: WorldConfig) -> VFLWorld:
    rng = np.random.default_rng([cfg.seed, 2])
    k = len(PARTIES)
    pans = _make_pans(rng, cfg.n_shared + k * cfg.n_local + cfg.n_test)
    pans_shared = pans[: cfg.n_shared]
    pans_test = pans[-cfg.n_test :]

    pat_shared = pattern_array(rng, cfg.n_shared, cfg.fraud_rate, PATTERN_SHARE)
    feats_shared = draw_population(rng, pat_shared)

    institutions: Dict[str, pd.DataFrame] = {}
    for i, party in enumerate(PARTIES):
        own = OWN_PATTERN[party]
        start = cfg.n_shared + i * cfg.n_local
        pans_local = pans[start : start + cfg.n_local]
        pat_local = pattern_array(rng, cfg.n_local, cfg.fraud_rate, {own: PATTERN_SHARE[own]})
        feats_local = draw_population(rng, pat_local)[party]

        shared_part = feats_shared[party].copy()
        shared_part.insert(0, "pan", pans_shared)
        shared_part[LOCAL_LABEL] = (pat_shared == own).astype(int)
        shared_part[REGISTRY_LABEL] = (pat_shared != NORMAL).astype(int)
        shared_part[VALUE_COLUMN] = draw_values(rng, pat_shared != NORMAL)

        local_part = feats_local.copy()
        local_part.insert(0, "pan", pans_local)
        local_part[LOCAL_LABEL] = (pat_local == own).astype(int)
        local_part[REGISTRY_LABEL] = (pat_local != NORMAL).astype(int)
        local_part[VALUE_COLUMN] = draw_values(rng, pat_local != NORMAL)

        book = pd.concat([shared_part, local_part], ignore_index=True)
        book = book.iloc[rng.permutation(len(book))].reset_index(drop=True)
        book.insert(0, "customer_id", [f"CUST-{_ID_PREFIX[party]}{j:06d}" for j in range(len(book))])
        institutions[party] = book

    pat_test = pattern_array(rng, cfg.n_test, cfg.fraud_rate, PATTERN_SHARE)
    feats_test = draw_population(rng, pat_test)
    test = pd.concat([feats_test[p] for p in PARTIES], axis=1)
    test.insert(0, "pan", pans_test)
    test.insert(0, "customer_id", [f"CUST-{_ID_PREFIX['test']}{j:06d}" for j in range(cfg.n_test)])
    test[PATTERN_COLUMN] = pat_test
    test[FRAUD_COLUMN] = (pat_test != NORMAL).astype(int)
    test[VALUE_COLUMN] = draw_values(rng, pat_test != NORMAL)

    truth = pd.DataFrame({"pan": pans_shared, PATTERN_COLUMN: pat_shared})
    return VFLWorld(cfg, institutions, test, truth, pans)


def write_world(world: VFLWorld, data_dir: Path | str) -> Dict[str, Path]:
    out = Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for party, df in world.institutions.items():
        paths[party] = out / f"{party}.csv"
        df.to_csv(paths[party], index=False, encoding="utf-8", float_format="%.6g")
    paths["eval_test"] = out / "eval_test.csv"
    world.eval_test.to_csv(paths["eval_test"], index=False, encoding="utf-8", float_format="%.6g")
    return paths


# --------------------------------------------------------------------------- #
# Event streams (used by the drift / delayed-label simulation)
# --------------------------------------------------------------------------- #
@dataclass
class EventBatch:
    Xs: Dict[str, np.ndarray]
    y: np.ndarray
    pattern: np.ndarray
    value: np.ndarray

    def __len__(self) -> int:
        return len(self.y)


def generate_events(
    rng: np.random.Generator, n: int, fraud_rate: float, regime: str = "baseline"
) -> EventBatch:
    pats = pattern_array(rng, n, fraud_rate, PATTERN_SHARE)
    feats = draw_population(rng, pats, regime=regime)
    y = (pats != NORMAL).astype(float)
    return EventBatch(
        Xs={p: party_matrix(feats[p], p) for p in PARTIES},
        y=y,
        pattern=pats,
        value=draw_values(rng, y),
    )
