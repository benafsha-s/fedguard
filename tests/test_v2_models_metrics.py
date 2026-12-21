"""SplitNN (non-linear VFL), rare-event metrics, calibration and value-aware thresholds."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.metrics import (PlattCalibrator, class_balance, evaluate_operating_point,
                         expected_calibration_error, false_positive_rate, fixed_threshold_flags,
                         net_savings, pattern_recall, pr_auc, precision, recall, recall_at_fpr,
                         roc_auc, threshold_at_fpr, value_aware_flags)
from src.model import LogisticRegressionNP
from src.splitnn import SplitNN, fit_early_stopping, sigmoid
from src.vfl_data import PATTERNS


# --------------------------------------------------------------------------- SplitNN correctness
def _numeric_grad(model, comp, name, Xb, yb, pres, eps=1e-6):
    p = model._params_of(comp)[name]
    num = np.zeros_like(p)
    for i in np.ndindex(p.shape):
        old = p[i]
        p[i] = old + eps
        lp, _ = model.loss_and_grads(Xb, yb, pres)
        p[i] = old - eps
        lm, _ = model.loss_and_grads(Xb, yb, pres)
        p[i] = old
        num[i] = (lp - lm) / (2 * eps)
    return num


def test_backprop_matches_finite_differences_including_wide_path_and_missing_parties():
    rng = np.random.default_rng(0)
    m = SplitNN({"a": 3, "b": 2, "c": 2}, embed_dim=4, top_hidden=5, seed=1)
    for comp in [*m.parties, "top"]:  # make every parameter matter
        for arr in m._params_of(comp).values():
            arr += rng.normal(0, 0.3, arr.shape)
    Xb = {"a": rng.normal(size=(9, 3)), "b": rng.normal(size=(9, 2)), "c": rng.normal(size=(9, 2))}
    yb = (rng.random(9) > 0.5).astype(float)
    pres = rng.random((9, 3)) > 0.35
    pres[:, 0] = True
    _, grads = m.loss_and_grads(Xb, yb, pres)
    for comp in [*m.parties, "top"]:
        for name in m._params_of(comp):
            np.testing.assert_allclose(grads[comp][name], _numeric_grad(m, comp, name, Xb, yb, pres),
                                       atol=1e-6, err_msg=f"{comp}.{name}")


def test_splitnn_learns_a_cross_party_interaction_that_linear_models_cannot():
    """label = same sign of one feature at bank X and one at bank Y (XOR): purely cross-institution."""
    rng = np.random.default_rng(1)
    n = 4000
    xa, xb = rng.normal(size=(n, 1)), rng.normal(size=(n, 1))
    y = ((xa[:, 0] * xb[:, 0]) > 0).astype(float)
    tr, te = slice(0, 3000), slice(3000, n)
    net = SplitNN({"a": 1, "b": 1}, embed_dim=6, top_hidden=16, lr=1e-2, seed=0)
    net.fit({"a": xa[tr], "b": xb[tr]}, y[tr], epochs=80, batch_size=128, neg_per_pos=None)
    auc_net = roc_auc_score(y[te], net.predict_logit({"a": xa[te], "b": xb[te]}))
    lin = LogisticRegressionNP(2, seed=0).fit(np.hstack([xa, xb])[tr], y[tr], epochs=30)
    auc_lin = roc_auc_score(y[te], lin.decision_function(np.hstack([xa, xb])[te]))
    assert auc_net > 0.9
    assert auc_lin < 0.6


def test_an_additive_model_over_parties_cannot_solve_it_either():
    """Without the hidden layer in the TOP model the architecture would be additive across parties."""
    rng = np.random.default_rng(2)
    xa, xb = rng.normal(size=(3000, 1)), rng.normal(size=(3000, 1))
    y = ((xa[:, 0] * xb[:, 0]) > 0).astype(float)
    # emulate an additive model: each party gets an independent score, summed
    s_a = LogisticRegressionNP(1, seed=0).fit(xa, y, epochs=20).decision_function(xa)
    s_b = LogisticRegressionNP(1, seed=0).fit(xb, y, epochs=20).decision_function(xb)
    assert roc_auc_score(y, s_a + s_b) < 0.6


def test_wire_hook_sees_only_embedding_messages_of_the_agreed_width():
    rng = np.random.default_rng(3)
    X = {"a": rng.normal(size=(600, 5)), "b": rng.normal(size=(600, 4))}
    y = np.zeros(600)
    y[:30] = 1
    seen = []
    net = SplitNN({"a": 5, "b": 4}, embed_dim=7, seed=0)
    net.fit(X, y, epochs=2, batch_size=64, neg_per_pos=5, wire=lambda p, s, arr: seen.append((p, s, arr.copy())))
    steps = -(-(30 + 150) // 64)  # all positives + 5 negatives per positive, batch 64
    assert len(seen) == 2 * 2 * steps  # epochs x parties x steps
    assert {p for p, _, _ in seen} == {"a", "b"}
    assert all(arr.shape[1] == 7 + 1 and arr.shape[0] <= 64 for _, _, arr in seen)  # embedding + skip score
    assert not any(arr.shape[1] == X[p].shape[1] for p, _, arr in seen)  # never the raw feature width


def test_negative_downsampling_epoch_size():
    X = {"a": np.random.default_rng(0).normal(size=(5000, 3))}
    y = np.zeros(5000)
    y[:25] = 1
    calls = []
    net = SplitNN({"a": 3}, seed=0)
    net.fit(X, y, epochs=1, batch_size=1000, neg_per_pos=10, wire=lambda *a: calls.append(a[2].shape[0]))
    assert sum(calls) == 25 * 11  # all positives + 10 negatives each
    with pytest.raises(ValueError):
        net.fit(X, np.zeros(5000), epochs=1)


def test_missing_party_is_scored_with_learned_default_embedding():
    rng = np.random.default_rng(4)
    X = {"a": rng.normal(size=(300, 3)), "b": rng.normal(size=(300, 2))}
    y = (X["a"][:, 0] > 1).astype(float)
    net = SplitNN({"a": 3, "b": 2}, seed=0)
    net.fit(X, y, epochs=5, batch_size=64, neg_per_pos=None, party_dropout=0.3)
    full = net.predict_logit(X)
    partial = net.predict_logit({"a": X["a"], "b": None})
    assert np.isfinite(partial).all() and not np.allclose(full, partial)
    explicit = np.ones((300, 2), bool)
    explicit[:, 1] = False
    np.testing.assert_allclose(net.predict_logit(X, present=explicit), partial)


def test_clone_state_roundtrip_and_frozen_parties():
    rng = np.random.default_rng(5)
    X = {"a": rng.normal(size=(400, 3)), "b": rng.normal(size=(400, 3))}
    y = (X["a"][:, 0] + X["b"][:, 1] > 1.2).astype(float)
    net = SplitNN({"a": 3, "b": 3}, seed=0)
    net.fit(X, y, epochs=3, neg_per_pos=None)
    before = net.state()
    twin = net.clone()
    np.testing.assert_allclose(twin.predict_logit(X), net.predict_logit(X))
    twin.fit(X, y, epochs=3, neg_per_pos=None)
    for comp in before:  # training the clone must not touch the original
        for k in before[comp]:
            np.testing.assert_array_equal(net._params_of(comp)[k], before[comp][k])
    frozen = net.clone()
    ref_b = frozen.state()["b"]
    frozen.fit(X, y, epochs=2, neg_per_pos=None, trainable={"a", "top"})
    for k in ref_b:
        np.testing.assert_array_equal(frozen.state()["b"][k], ref_b[k])
    assert not np.allclose(frozen.state()["a"]["W"], before["a"]["W"])


def test_proximal_term_keeps_fine_tuned_parameters_near_the_anchor():
    rng = np.random.default_rng(6)
    X = {"a": rng.normal(size=(500, 3)), "b": rng.normal(size=(500, 2))}
    y = (X["a"][:, 2] > 1).astype(float)
    base = SplitNN({"a": 3, "b": 2}, seed=0)
    base.fit(X, y, epochs=3, neg_per_pos=None)
    anchor = base.state()
    free, tied = base.clone(lr=1e-2), base.clone(lr=1e-2)
    flip = 1 - y
    free.fit(X, flip, epochs=10, neg_per_pos=None)
    tied.fit(X, flip, epochs=10, neg_per_pos=None, prox=50.0, anchor=anchor)
    d_free = np.linalg.norm(free.parameter_vector() - base.parameter_vector())
    d_tied = np.linalg.norm(tied.parameter_vector() - base.parameter_vector())
    assert d_tied < 0.5 * d_free


def test_early_stopping_restores_the_best_validation_checkpoint():
    rng = np.random.default_rng(7)
    X = {"a": rng.normal(size=(3000, 4))}
    y = ((X["a"][:, 0] + 0.5 * rng.normal(size=3000)) > 1.8).astype(float)
    net = SplitNN({"a": 4}, seed=0)
    info = fit_early_stopping(net, {"a": X["a"][:2000]}, y[:2000], {"a": X["a"][2000:]}, y[2000:],
                              max_epochs=60, patience=9, neg_per_pos=10)
    assert 0 < info["best_epoch"] <= info["epochs_run"] <= 60
    from sklearn.metrics import average_precision_score
    ap = average_precision_score(y[2000:], net.predict_logit({"a": X["a"][2000:]}))
    assert ap == pytest.approx(info["best_val_pr_auc"], abs=1e-9)


# --------------------------------------------------------------------------- class-imbalance metrics
def test_class_balance_reports_prevalence_and_ratio():
    cb = class_balance(np.array([0] * 990 + [1] * 10))
    assert cb == {"n": 1000, "n_pos": 10, "n_neg": 990, "prevalence": 0.01, "imbalance_ratio": 99.0}
    assert class_balance(np.zeros(5))["imbalance_ratio"] == float("inf")


def test_random_scorer_has_pr_auc_equal_to_prevalence_but_roc_auc_half():
    rng = np.random.default_rng(0)
    y = (rng.random(200000) < 0.009).astype(int)
    s = rng.random(200000)
    assert roc_auc(y, s) == pytest.approx(0.5, abs=0.03)
    assert pr_auc(y, s) == pytest.approx(y.mean(), abs=0.004)


def test_roc_auc_flatters_a_rare_event_scorer_that_pr_auc_exposes():
    rng = np.random.default_rng(1)
    y = (rng.random(100000) < 0.009).astype(int)
    s = rng.normal(size=100000) + 1.8 * y  # a decent-looking classifier
    assert roc_auc(y, s) > 0.85
    assert pr_auc(y, s) < 0.25  # same scores, far less impressive once precision is considered


def test_degenerate_labels_do_not_crash():
    assert np.isnan(roc_auc(np.zeros(10), np.arange(10)))
    assert np.isnan(pr_auc(np.zeros(10), np.arange(10)))
    assert np.isnan(false_positive_rate(np.ones(4), np.ones(4)))
    assert precision(np.array([1, 0]), np.array([False, False])) == 0.0


def test_rate_helpers_on_a_hand_computed_example():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    flags = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0], bool)
    assert recall(y, flags) == 0.75
    assert false_positive_rate(y, flags) == pytest.approx(1 / 6)
    assert precision(y, flags) == 0.75


def test_threshold_and_recall_at_fixed_fpr():
    rng = np.random.default_rng(2)
    y = np.r_[np.zeros(20000), np.ones(200)].astype(int)
    s = np.r_[rng.normal(size=20000), rng.normal(loc=2.5, size=200)]
    thr = threshold_at_fpr(s, y, 0.01)
    assert (s[y == 0] > thr).mean() == pytest.approx(0.01, abs=0.0006)
    assert recall_at_fpr(s, y, 0.01) == pytest.approx((s[y == 1] > thr).mean())
    assert recall_at_fpr(s, y, 0.05) > recall_at_fpr(s, y, 0.01)


def test_pattern_recall_with_flags_or_scores():
    pats = np.array(list(PATTERNS) * 2 + ["normal"] * 4, dtype=object)
    flags = np.array([1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1], bool)
    out = pattern_recall(flags, pats)
    assert out == {"smurfing": 1.0, "mule_hop": 0.0, "thin_file_default": 0.5, "layering": 0.0}
    scores = flags.astype(float)
    assert pattern_recall(scores, pats, threshold=0.5) == out


# --------------------------------------------------------------------------- calibration
def test_platt_calibration_repairs_scores_from_rebalanced_training():
    rng = np.random.default_rng(3)
    n = 60000
    true_logit = rng.normal(-5.0, 2.0, size=n)
    y = (rng.random(n) < sigmoid(true_logit)).astype(float)  # ~1-2% prevalence
    model_logit = true_logit + 3.0  # as if trained with heavy negative downsampling: over-confident
    fit, hold = slice(0, 30000), slice(30000, n)
    raw = sigmoid(model_logit[hold])
    cal = PlattCalibrator().fit(model_logit[fit], y[fit])
    fixed = cal.predict_proba(model_logit[hold])
    assert expected_calibration_error(y[hold], fixed) < 0.35 * expected_calibration_error(y[hold], raw)
    assert abs(fixed.mean() - y[hold].mean()) < 0.003
    assert cal.b < -1.5 and cal.a == pytest.approx(1.0, abs=0.25)  # learns the prior shift


def test_platt_requires_both_classes_and_is_monotone():
    with pytest.raises(ValueError):
        PlattCalibrator().fit(np.arange(5.0), np.zeros(5))
    cal = PlattCalibrator().fit(np.linspace(-3, 3, 400), (np.linspace(-3, 3, 400) > 0.5).astype(float))
    p = cal.predict_proba(np.linspace(-5, 5, 50))
    assert (np.diff(p) >= 0).all() and cal.a > 0


# --------------------------------------------------------------------------- value-aware thresholds
def test_value_aware_rule_is_expected_cost_break_even():
    p = np.array([0.02, 0.02, 0.02, 0.5])
    v = np.array([10_000, 125_000, 130_000, 4_000])
    flags = value_aware_flags(p, v, 2500.0)
    assert flags.tolist() == [False, True, True, False]  # 0.02 * 125000 == 2500 is flagged (>=)
    assert value_aware_flags(np.array([0.05]), np.array([50_000.0]), 2500.0)[0]
    with pytest.raises(ValueError):
        value_aware_flags(p, v, 0.0)


def test_value_aware_threshold_falls_as_transaction_value_rises():
    p = np.full(5, 0.05)
    values = np.array([5_000, 20_000, 50_000, 100_000, 400_000])
    flags = value_aware_flags(p, values, 2500.0)
    assert flags.tolist() == [False, False, True, True, True]  # same risk, flagged only when it is worth it
    assert (np.diff(flags.astype(int)) >= 0).all()


def test_net_savings_is_value_caught_minus_review_costs():
    y = np.array([1, 1, 0, 0])
    value = np.array([100_000.0, 50_000.0, 30_000.0, 10_000.0])
    flags = np.array([True, False, True, False])
    assert net_savings(y, flags, value, 2500.0) == 100_000 - 2 * 2500
    assert net_savings(y, np.zeros(4, bool), value, 2500.0) == 0.0


def test_fixed_threshold_policy_is_the_v1_rule():
    assert fixed_threshold_flags(np.array([0.49, 0.5, 0.9])).tolist() == [False, True, True]


def test_evaluate_operating_point_fields_are_consistent():
    rng = np.random.default_rng(4)
    n = 20000
    pats = np.array(["normal"] * n, dtype=object)
    pats[:60] = "smurfing"
    pats[60:120] = "layering"
    y = (pats != "normal").astype(int)
    s = rng.normal(size=n) + 3.0 * y
    value = rng.lognormal(10, 1, size=n)
    flags = s > 2.0
    op = evaluate_operating_point("m", "policy", y, s, flags, value, pats, 2500.0, 0.01)
    assert op.recall == pytest.approx(recall(y, flags)) and op.fpr == pytest.approx(false_positive_rate(y, flags))
    assert op.alert_rate == pytest.approx(flags.mean())
    assert 0 < op.value_recall <= 1 and op.pr_auc < op.roc_auc
    assert op.net_savings_inr == pytest.approx(net_savings(y, flags, value, 2500.0))
    assert set(op.pattern_recall) == set(op.pattern_recall_at_1pct_fpr) == set(PATTERNS)
