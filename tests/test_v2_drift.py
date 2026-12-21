"""Delayed labels (30 days) and a mid-simulation fraud pattern shift."""
from __future__ import annotations

import numpy as np
import pytest

from src.drift import (STRATEGIES, DriftConfig, build_stream, matured_mask, regime_at, run_drift)
from src.vfl_data import PARTIES, party_features


# --------------------------------------------------------------------------- label-delay mechanics
def test_label_matures_exactly_delay_days_after_the_event():
    day = np.array([0, 29, 30, 31, 59, 60])
    assert matured_mask(day, now=60, delay=30).tolist() == [True, True, True, False, False, False]
    assert matured_mask(day, now=59, delay=30).tolist() == [True, True, False, False, False, False]
    assert matured_mask(day, now=60, delay=0).tolist() == [True] * 6
    assert not matured_mask(np.array([10]), now=39, delay=30)[0]


def test_regime_switches_on_the_drift_day():
    assert regime_at(59, 60) == "baseline" and regime_at(60, 60) == "drifted" and regime_at(149, 60) == "drifted"


def test_stream_layout_and_the_mid_stream_pattern_shift():
    cfg = DriftConfig(n_days=40, drift_day=20, events_per_day=500, fraud_rate=0.01)
    Xs, y, pattern, day = build_stream(cfg, np.random.default_rng(0))
    assert len(y) == 40 * 500 and day.min() == 0 and day.max() == 39
    assert set(np.bincount(day)) == {500}
    assert y.mean() == pytest.approx(0.01, abs=0.001)
    cv_col = list(party_features("bank_a")).index("amount_cv")
    smurf = pattern == "smurfing"
    pre, post = smurf & (day < 20), smurf & (day >= 20)
    assert Xs["bank_a"][post, cv_col].mean() > Xs["bank_a"][pre, cv_col].mean() + 1.5  # z-units: structuring flips


# --------------------------------------------------------------------------- the simulation (shared fixture)
@pytest.fixture(scope="module")
def drift(v2):
    return v2.drift


def test_rounds_cover_the_timeline_and_all_strategies(drift):
    cfg = drift.config
    assert [r.day for r in drift.rounds] == list(range(cfg.round_every, cfg.n_days + 1, cfg.round_every))
    assert {r.regime for r in drift.rounds} == {"baseline", "drifted"}
    assert all(set(r.pr_auc) == set(STRATEGIES) for r in drift.rounds)
    assert all(r.regime == regime_at(r.day, cfg.drift_day) for r in drift.rounds)


def test_delayed_strategy_has_no_post_drift_labels_until_the_delay_has_elapsed(drift):
    cfg = drift.config
    first_label_day = cfg.drift_day + cfg.label_delay_days
    for r in drift.rounds:
        if r.day < first_label_day:
            assert r.matured_post_drift_positives["delayed"] == 0, r.day
    assert any(r.matured_post_drift_positives["delayed"] > 0 for r in drift.rounds if r.day >= first_label_day)
    # the instant (no-delay) strategy sees post-drift fraud almost immediately
    just_after = next(r for r in drift.rounds if r.day > cfg.drift_day)
    assert just_after.matured_post_drift_positives["instant"] > 0


def test_known_labels_only_grow_and_instant_always_knows_at_least_as_much(drift):
    for strat in ("delayed", "instant"):
        counts = [r.matured_events[strat] for r in drift.rounds]
        assert counts == sorted(counts)
    for r in drift.rounds:
        assert r.matured_events["instant"] >= r.matured_events["delayed"]
        assert r.matured_post_drift_positives["instant"] >= r.matured_post_drift_positives["delayed"]


def test_concept_drift_hurts_a_model_that_never_updates(drift):
    pre = drift.pre_drift_mean("static")
    assert drift.trough("static") < 0.5 * pre
    assert np.mean(drift.post_drift("static")) < pre - 0.2
    first = next(r for r in drift.rounds if r.regime == "drifted")
    assert first.drifted_recall_at_budget["static"] < 0.5 * max(
        r.drifted_recall_at_budget["static"] for r in drift.rounds if r.regime == "baseline")


def test_delayed_label_model_adapts_after_labels_mature(drift):
    cfg = drift.config
    pre = drift.pre_drift_mean("static")
    assert drift.final("delayed") > drift.final("static") + 0.15
    assert drift.final("delayed") > 0.7 * pre  # it recovers
    blind = [r for r in drift.rounds if cfg.drift_day <= r.day < cfg.drift_day + cfg.label_delay_days]
    assert blind  # the blind window exists: drift has happened, no post-drift label has matured yet
    for r in blind:  # ...but it cannot recover before it can know anything
        assert r.pr_auc["delayed"] < 0.7 * pre, r.day


def test_label_delay_has_a_measurable_cost(drift):
    assert np.mean(drift.post_drift("instant")) > np.mean(drift.post_drift("delayed")) > np.mean(drift.post_drift("static"))
    d_inst, d_del = drift.recovery_day("instant", 0.7), drift.recovery_day("delayed", 0.7)
    assert d_inst is not None and d_del is not None and d_inst <= d_del
    assert drift.recovery_day("static", 0.7) is None
    assert d_del >= drift.config.drift_day + drift.config.label_delay_days  # cannot beat the label lag


def test_before_any_label_matures_delayed_and_static_are_the_same_model(drift):
    early = [r for r in drift.rounds if r.matured_events["delayed"] == 0]
    assert early
    for r in early:
        assert r.pr_auc["delayed"] == r.pr_auc["static"]


def test_drift_is_deterministic_for_a_seed():
    cfg = DriftConfig(seed=11, n_days=40, drift_day=20, label_delay_days=10, round_every=10,
                      events_per_day=200, archive_events=8000, eval_events=4000, fraud_rate=0.02,
                      max_epochs_archive=6, update_epochs=2)
    a, b = run_drift(cfg), run_drift(cfg)
    assert a.series("static") == b.series("static") and a.series("delayed") == b.series("delayed")


def test_zero_delay_makes_the_delayed_strategy_match_instant():
    cfg = DriftConfig(seed=12, n_days=40, drift_day=20, label_delay_days=0, round_every=10,
                      events_per_day=200, archive_events=8000, eval_events=4000, fraud_rate=0.02,
                      max_epochs_archive=6, update_epochs=2)
    res = run_drift(cfg)
    for r in res.rounds:
        assert r.matured_events["delayed"] == r.matured_events["instant"]
        assert r.matured_post_drift_positives["delayed"] == r.matured_post_drift_positives["instant"]
