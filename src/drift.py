"""Delayed labels + concept drift simulation.

Timeline (days 0 .. n_days):

* A stream of PSI-aligned customer activity arrives, ``events_per_day`` per day.
* Fraud labels are CONFIRMED late: the label of an event on day ``t`` is only
  usable from day ``t + label_delay_days`` (default 30). Chargebacks, STRs and
  default declarations all lag the behaviour they describe.
* On ``drift_day`` the attackers adapt. Smurfing becomes "slow-drip" (lower
  velocity, randomised amounts, daytime) and mule accounts hold funds longer
  with more hops. Layering and thin-file default do not change.
* Every ``round_every`` days a new evaluation batch is drawn from the CURRENT
  regime and three strategies are scored on it:

    static   trained once on the pre-simulation archive, never updated
    delayed  re-fine-tuned each round on labels that have matured (30-day lag)
    instant  same, but with immediate labels (an unattainable upper bound)

Because the delayed strategy cannot know about post-drift fraud until its
labels mature, its dip is deeper and longer than the instant strategy's: the
cost of label delay is measured, not assumed.

Alert thresholds here are label-free: the evaluation flags the top
``alert_budget`` share of traffic by score (an analyst-capacity rule), so no
delayed label is needed to operate the model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score

from .splitnn import SplitNN, fit_early_stopping
from .vfl_data import PARTIES, PARTY_DIMS, EventBatch, generate_events

STRATEGIES = ("static", "delayed", "instant")


@dataclass
class DriftConfig:
    seed: int = 7
    n_days: int = 150
    drift_day: int = 60
    label_delay_days: int = 30
    round_every: int = 10
    events_per_day: int = 600
    archive_events: int = 60000
    eval_events: int = 30000
    fraud_rate: float = 0.009
    alert_budget: float = 0.01
    window_days: int = 60
    max_epochs_archive: int = 80
    update_epochs: int = 8
    update_lr: float = 2e-3
    neg_per_pos: int = 50
    min_positives_to_update: int = 20
    embed_dim: int = 8
    top_hidden: int = 16


@dataclass
class DriftRound:
    day: int
    regime: str
    pr_auc: Dict[str, float]
    recall_at_budget: Dict[str, float]
    drifted_recall_at_budget: Dict[str, float]  # smurfing + mule only (the typologies that changed)
    matured_events: Dict[str, int]
    matured_post_drift_positives: Dict[str, int]


@dataclass
class DriftResult:
    config: DriftConfig
    rounds: List[DriftRound] = field(default_factory=list)

    def series(self, strategy: str, metric: str = "pr_auc") -> List[float]:
        return [getattr(r, metric)[strategy] for r in self.rounds]

    def pre_drift_mean(self, strategy: str) -> float:
        vals = [r.pr_auc[strategy] for r in self.rounds if r.day < self.config.drift_day]
        return float(np.mean(vals))

    def post_drift(self, strategy: str, metric: str = "pr_auc") -> List[float]:
        return [getattr(r, metric)[strategy] for r in self.rounds if r.day >= self.config.drift_day]

    def trough(self, strategy: str) -> float:
        return float(min(self.post_drift(strategy)))

    def final(self, strategy: str) -> float:
        return float(self.rounds[-1].pr_auc[strategy])

    def recovery_day(self, strategy: str, fraction: float = 0.9) -> Optional[int]:
        """First post-drift round at which PR-AUC is back to ``fraction`` of the pre-drift level."""
        target = fraction * self.pre_drift_mean("static")
        for r in self.rounds:
            if r.day >= self.config.drift_day and r.pr_auc[strategy] >= target:
                return r.day
        return None


def matured_mask(event_day: np.ndarray, now: int, delay: int) -> np.ndarray:
    """An event's label is usable from ``event_day + delay`` onward."""
    return np.asarray(event_day) + delay <= now


def regime_at(day: int, drift_day: int) -> str:
    return "drifted" if day >= drift_day else "baseline"


def build_stream(cfg: DriftConfig, rng: np.random.Generator):
    n_pre = cfg.drift_day * cfg.events_per_day
    n_post = (cfg.n_days - cfg.drift_day) * cfg.events_per_day
    pre = generate_events(rng, n_pre, cfg.fraud_rate, "baseline")
    post = generate_events(rng, n_post, cfg.fraud_rate, "drifted")
    Xs = {p: np.vstack([pre.Xs[p], post.Xs[p]]) for p in PARTIES}
    y = np.concatenate([pre.y, post.y])
    pattern = np.concatenate([pre.pattern, post.pattern])
    day = np.arange(len(y)) // cfg.events_per_day  # events are already shuffled within a regime
    return Xs, y, pattern, day


def _alert_recall(score: np.ndarray, y: np.ndarray, budget: float, mask: Optional[np.ndarray] = None) -> float:
    thr = np.quantile(score, 1.0 - budget)  # label-free: top `budget` share of traffic
    sel = (y == 1) if mask is None else ((y == 1) & mask)
    return float((score[sel] > thr).mean()) if sel.any() else float("nan")


def run_drift(cfg: DriftConfig) -> DriftResult:
    rng = np.random.default_rng([cfg.seed, 21])
    eval_rng = np.random.default_rng([cfg.seed, 22])
    Xs, y, pattern, day = build_stream(cfg, rng)

    archive = generate_events(rng, cfg.archive_events, cfg.fraud_rate, "baseline")
    cut = int(0.8 * len(archive))
    base = SplitNN(PARTY_DIMS, cfg.embed_dim, cfg.top_hidden, seed=cfg.seed)
    fit_early_stopping(
        base, {p: archive.Xs[p][:cut] for p in PARTIES}, archive.y[:cut],
        {p: archive.Xs[p][cut:] for p in PARTIES}, archive.y[cut:],
        max_epochs=cfg.max_epochs_archive, neg_per_pos=cfg.neg_per_pos, party_dropout=0.1)

    delays = {"delayed": cfg.label_delay_days, "instant": 0}
    models = {"static": base,
              "delayed": base.clone(lr=cfg.update_lr, seed=cfg.seed + 1),
              "instant": base.clone(lr=cfg.update_lr, seed=cfg.seed + 2)}

    result = DriftResult(cfg)
    for d in range(cfg.round_every, cfg.n_days + 1, cfg.round_every):
        counts: Dict[str, int] = {"static": 0}
        post_pos: Dict[str, int] = {"static": 0}
        for name, delay in delays.items():
            known = matured_mask(day, d, delay)
            counts[name] = int(known.sum())
            post_pos[name] = int((known & (day >= cfg.drift_day) & (y == 1)).sum())
            window = known & (day > d - delay - cfg.window_days)
            if int(y[window].sum()) >= cfg.min_positives_to_update:
                models[name].fit({p: Xs[p][window] for p in PARTIES}, y[window], epochs=cfg.update_epochs,
                                 neg_per_pos=cfg.neg_per_pos)

        regime = regime_at(d, cfg.drift_day)
        ev: EventBatch = generate_events(eval_rng, cfg.eval_events, cfg.fraud_rate, regime)
        ev_drifted = np.isin(ev.pattern, ("smurfing", "mule_hop"))
        pr, rec, rec_d = {}, {}, {}
        for name, model in models.items():
            s = model.predict_logit(ev.Xs)
            pr[name] = float(average_precision_score(ev.y, s))
            rec[name] = _alert_recall(s, ev.y, cfg.alert_budget)
            rec_d[name] = _alert_recall(s, ev.y, cfg.alert_budget, ev_drifted)
        result.rounds.append(DriftRound(d, regime, pr, rec, rec_d, counts, post_pos))
    return result
