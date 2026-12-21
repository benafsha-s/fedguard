"""Personalization: no-regret fine-tuning, recall-floor blending, and the measured gain."""
from __future__ import annotations

import numpy as np
import pytest

from src.model import LogisticRegressionNP
from src.personalize import (LocalBook, PersonalizationConfig, PersonalizedModel, ValidationSet,
                             own_recall_at_fpr, personalize)
from src.splitnn import SplitNN
from src.vfl_data import OWN_PATTERN, PARTIES, PATTERNS


# --------------------------------------------------------------------------- tiny controlled scenario
def _scenario(seed=0, n=2400, train_global=True):
    rng = np.random.default_rng(seed)
    X = {"a": rng.normal(size=(n, 3)), "b": rng.normal(size=(n, 3))}
    y_own = (X["a"][:, 0] + 0.35 * rng.normal(size=n) > 1.9).astype(float)   # visible at institution "a"
    y_other = (X["b"][:, 0] + 0.35 * rng.normal(size=n) > 1.9).astype(float)  # visible only at "b"
    y_reg = np.maximum(y_own, y_other)
    tr, va = slice(0, 1600), slice(1600, n)
    net = SplitNN({"a": 3, "b": 3}, embed_dim=4, top_hidden=8, seed=seed)
    if train_global:
        net.fit({k: v[tr] for k, v in X.items()}, y_reg[tr], epochs=15, neg_per_pos=10)
    spec = LogisticRegressionNP(3, seed=0).fit(X["a"][tr], y_own[tr], epochs=30)
    book = LocalBook({k: v[tr] for k, v in X.items()}, np.ones((1600, 2), bool), y_reg[tr])
    val = ValidationSet({k: v[va] for k, v in X.items()}, y_reg[va], y_own[va])
    return net, spec, book, val


def test_own_recall_at_fpr_hand_computed():
    score = np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.05, 0.95])
    y_reg = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    y_own = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    # clean customers: 7 of them; flagging the top 1/7 => threshold at their max (0.6) -> both own cases exceed it
    assert own_recall_at_fpr(score, y_reg, y_own, 1 / 7) == 1.0
    assert np.isnan(own_recall_at_fpr(score, y_reg, np.zeros(10), 0.1))


def test_personalized_model_logit_is_global_plus_lambda_times_specialist():
    net, spec, book, val = _scenario()
    g = net.predict_logit(val.Xs)
    s = spec.decision_function(val.Xs["a"])
    np.testing.assert_allclose(PersonalizedModel("a", net, spec, 0.0).logit(val.Xs), g)
    np.testing.assert_allclose(PersonalizedModel("a", net, spec, 0.7).logit(val.Xs), g + 0.7 * s)


def test_zero_finetune_epochs_returns_the_global_parameters_untouched():
    net, spec, book, val = _scenario()
    pm, rep = personalize(net, "a", spec, book, val, PersonalizationConfig(finetune_epochs=0))
    assert not rep.finetune_accepted and rep.finetune_epoch == 0 and rep.param_shift == 0.0
    assert rep.val_score_finetuned == rep.val_score_global
    np.testing.assert_allclose(pm.model.parameter_vector(), net.parameter_vector())


def test_finetuning_is_no_regret_on_validation_and_never_mutates_the_global_model():
    net, spec, book, val = _scenario(seed=1)
    before = net.parameter_vector().copy()
    pm, rep = personalize(net, "a", spec, book, val, PersonalizationConfig(finetune_epochs=6))
    assert rep.val_score_finetuned >= rep.val_score_global
    np.testing.assert_array_equal(net.parameter_vector(), before)
    if rep.finetune_accepted:
        assert rep.param_shift > 0
    assert np.isfinite(rep.param_shift)


def test_only_own_encoder_and_top_move_during_local_finetuning():
    net, spec, book, val = _scenario(seed=2)
    pm, _ = personalize(net, "a", spec, book, val, PersonalizationConfig(finetune_epochs=4))
    for k, v in net.state()["b"].items():  # the other institution's encoder is frozen
        np.testing.assert_array_equal(pm.model.state()["b"][k], v)


def test_blend_weight_is_the_smallest_lambda_that_clears_the_recall_floor():
    net, spec, book, val = _scenario(seed=3, train_global=False)  # untrained global: weak on own typology
    cfg = PersonalizationConfig(finetune_epochs=0, lambdas=(0.0, 0.5, 2.0, 8.0), floor_tolerance=0.0, floor_fpr=0.02)
    pm, rep = personalize(net, "a", spec, book, val, cfg)
    assert rep.floor_met and rep.lam > 0
    assert rep.own_recall_val_personalized >= rep.own_recall_val_specialist - 1e-12
    earlier = [r for lam, r in rep.candidates if lam < rep.lam]
    assert all(r < rep.own_recall_val_specialist for r in earlier)  # nothing smaller satisfied it
    assert pm.lam == rep.lam


def test_no_blending_when_the_global_model_already_meets_the_floor():
    net, spec, book, val = _scenario(seed=4)
    cfg = PersonalizationConfig(finetune_epochs=0, floor_tolerance=1.0)  # floor = specialist - 1.0: always met
    pm, rep = personalize(net, "a", spec, book, val, cfg)
    assert rep.lam == 0.0 and rep.floor_met


def test_unmeetable_floor_is_reported_honestly():
    net, spec, book, val = _scenario(seed=5, train_global=False)
    cfg = PersonalizationConfig(finetune_epochs=0, lambdas=(0.0,), floor_tolerance=0.0)
    _, rep = personalize(net, "a", spec, book, val, cfg)
    assert rep.lam == 0.0 and not rep.floor_met


def test_nothing_to_protect_without_own_typology_fraud_in_validation():
    net, spec, book, val = _scenario(seed=6)
    val = ValidationSet(val.Xs, val.y_registry, np.zeros_like(val.y_own))
    _, rep = personalize(net, "a", spec, book, val, PersonalizationConfig(finetune_epochs=0))
    assert rep.lam == 0.0 and rep.floor_met


# --------------------------------------------------------------------------- measured end-to-end gain
def test_joint_training_alone_causes_negative_transfer_on_own_typology(v2):
    rows = v2.negative_transfer_table()
    gap_global = np.mean([r["own_global"] - r["own_siloed"] for r in rows])
    assert gap_global < -0.08
    assert all(r["own_global"] < r["own_siloed"] for r in rows)


def test_personalization_recovers_most_of_the_own_typology_recall(v2):
    rows = v2.negative_transfer_table()
    gap_global = np.mean([r["own_global"] - r["own_siloed"] for r in rows])
    gap_pers = np.mean([r["own_personalized"] - r["own_siloed"] for r in rows])
    assert gap_pers > gap_global + 0.07  # personalization gain
    assert gap_pers > -0.15  # and it is close to the siloed specialist
    assert all(r["own_personalized"] > r["own_global"] for r in rows)


def test_personalized_models_still_beat_siloed_on_cross_institution_fraud(v2):
    rows = v2.negative_transfer_table()
    cross_siloed = np.mean([r["cross_siloed"] for r in rows])
    cross_pers = np.mean([r["cross_personalized"] for r in rows])
    cross_global = np.mean([r["cross_global"] for r in rows])
    assert cross_siloed < 0.06  # a siloed model is blind to the other typologies
    assert cross_pers > cross_siloed + 0.10
    assert cross_global >= cross_pers - 1e-9  # the trade-off is real: no free lunch at a fixed alert budget


def test_personalized_pr_auc_clearly_beats_the_best_siloed_baseline(v2):
    best_siloed = max(v2.models[f"siloed_v1:{p}"].pr_auc for p in PARTIES)
    mean_personalized = np.mean([v2.models[f"personalized:{p}"].pr_auc for p in PARTIES])
    assert mean_personalized > 1.5 * best_siloed
    assert v2.models["vfl_splitnn"].pr_auc >= mean_personalized  # global model is the aggregate-PR-AUC ceiling


def test_personalization_reports_are_consistent(v2):
    assert set(v2.personalization) == set(PARTIES)
    for p, rep in v2.personalization.items():
        assert rep.party == p and rep.floor_met and rep.lam >= 0
        assert rep.val_score_finetuned >= rep.val_score_global
        assert rep.own_recall_val_personalized >= rep.own_recall_val_specialist - 1e-12
        assert rep.own_recall_val_global <= rep.own_recall_val_specialist + 1e-12
        assert len(rep.candidates) == len(PersonalizationConfig().lambdas)


def test_recall_is_reported_per_typology_for_every_model(v2):
    for m in v2.models.values():
        assert set(m.pattern_recall) == set(m.pattern_recall_at_1pct_fpr) == set(PATTERNS)
    own = {p: OWN_PATTERN[p] for p in PARTIES}
    for p in PARTIES:  # siloed models are blind outside their own slice
        rec = v2.models[f"siloed_v1:{p}"].pattern_recall_at_1pct_fpr
        assert rec[own[p]] > 0.6
        assert max(rec[q] for q in PATTERNS if q != own[p]) < 0.2
