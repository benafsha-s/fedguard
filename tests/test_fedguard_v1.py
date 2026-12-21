"""FedGuard test-suite.

Covers: (1) FedAvg math, (2) DPDP auditor PASS / FAIL behaviour, (3) the NumPy
model, (4) data / node privacy properties, (5) differential-privacy noise, and
(6) the headline claim - federated beats every siloed institution on ROC-AUC.

Run:  py -m pytest -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_simulation_v1 import SimulationConfig, run_experiment  # noqa: E402
from src.data_gen import (  # noqa: E402
    FEATURE_COLUMNS,
    GLOBAL_TEST_ID,
    N_FEATURES,
    NODE_IDS,
    NODE_PATTERN,
    NORMAL,
    PATTERN_COLUMN,
    PII_COLUMNS,
    RISK_PATTERNS,
    generate_all,
    load_dataset,
    pii_values,
)
from src.model import LogisticRegressionNP, evaluate_model, sigmoid  # noqa: E402
from src.node import DPConfig, LocalNode, apply_dp, payload_to_json  # noqa: E402
from src.server import DPDPAuditor, FedAvgServer, federated_average  # noqa: E402


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #
def make_payload(node_id: str = "bank_a", n: int = 100, dim: int = N_FEATURES, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "node_id": node_id,
        "num_samples": n,
        "weights": [float(x) for x in rng.normal(size=dim)],
        "bias": float(rng.normal()),
    }


@pytest.fixture()
def auditor() -> DPDPAuditor:
    return DPDPAuditor(expected_dim=N_FEATURES, allowed_nodes=NODE_IDS)


@pytest.fixture(scope="module")
def small_data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    return generate_all(d, seed=3, n_per_node=800, n_test=1200)


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    root = tmp_path_factory.mktemp("sim")
    cfg = SimulationConfig(
        seed=7, rounds=12, local_epochs=1, n_per_node=1500, n_test=2500,
        data_dir=root / "data", artifacts_dir=root / "artifacts", verbose=False,
    )
    return run_experiment(cfg)


# --------------------------------------------------------------------------- #
# 1. FedAvg math
# --------------------------------------------------------------------------- #
def test_fedavg_matches_manual_sample_weighted_mean():
    updates = [
        (np.array([1.0, 2.0]), 0.5, 100),
        (np.array([3.0, 4.0]), 1.5, 300),
    ]
    w, b = federated_average(updates)
    # coefficients 100/400 = 0.25 and 300/400 = 0.75
    np.testing.assert_allclose(w, 0.25 * np.array([1.0, 2.0]) + 0.75 * np.array([3.0, 4.0]))
    assert w.tolist() == pytest.approx([2.5, 3.5])
    assert b == pytest.approx(0.25 * 0.5 + 0.75 * 1.5)


def test_fedavg_with_equal_counts_is_plain_mean():
    rng = np.random.default_rng(0)
    ws = [rng.normal(size=5) for _ in range(4)]
    bs = rng.normal(size=4)
    w, b = federated_average([(w_, float(b_), 50) for w_, b_ in zip(ws, bs)])
    np.testing.assert_allclose(w, np.mean(ws, axis=0))
    assert b == pytest.approx(float(np.mean(bs)))


def test_fedavg_larger_node_pulls_harder_and_single_node_is_identity():
    big_small = [(np.array([0.0]), 0.0, 1), (np.array([10.0]), 0.0, 9)]
    assert federated_average(big_small)[0][0] == pytest.approx(9.0)
    w, b = federated_average([(np.array([1.0, -2.0]), 0.3, 42)])
    assert w.tolist() == [1.0, -2.0] and b == pytest.approx(0.3)


@pytest.mark.parametrize(
    "updates",
    [
        [],
        [(np.array([1.0]), 0.0, 0)],
        [(np.array([1.0]), 0.0, -5)],
        [(np.array([1.0, 2.0]), 0.0, 10), (np.array([1.0]), 0.0, 10)],
    ],
)
def test_fedavg_rejects_invalid_inputs(updates):
    with pytest.raises(ValueError):
        federated_average(updates)


def test_server_aggregates_only_audited_json_payloads():
    server = FedAvgServer(3, ["bank_a", "bank_b"])
    p1 = {"node_id": "bank_a", "num_samples": 100, "weights": [1.0, 2.0, 3.0], "bias": 1.0}
    p2 = {"node_id": "bank_b", "num_samples": 300, "weights": [5.0, 6.0, 7.0], "bias": 3.0}
    reports = server.run_round([json.dumps(p1), json.dumps(p2)])
    assert all(r.passed for r in reports)
    w, b = server.global_params()
    assert w.tolist() == pytest.approx([4.0, 5.0, 6.0])
    assert b == pytest.approx(2.5)
    assert server.round == 1


def test_rejected_payload_never_influences_global_model():
    server = FedAvgServer(3, ["bank_a", "bank_b"])
    good = {"node_id": "bank_a", "num_samples": 100, "weights": [1.0, 1.0, 1.0], "bias": 1.0}
    evil = {"node_id": "bank_b", "num_samples": 10_000, "weights": [999.0, 999.0, 999.0], "bias": 999.0,
            "customer_id": "CUST-A000001"}
    reports = server.run_round([json.dumps(good), json.dumps(evil)])
    assert [r.passed for r in reports] == [True, False]
    w, b = server.global_params()
    assert w.tolist() == pytest.approx([1.0, 1.0, 1.0]) and b == pytest.approx(1.0)


def test_duplicate_submission_in_same_round_is_rejected():
    server = FedAvgServer(2, ["bank_a"])
    p = {"node_id": "bank_a", "num_samples": 10, "weights": [1.0, 2.0], "bias": 0.0}
    first, second = server.receive(json.dumps(p)), server.receive(json.dumps(p))
    assert first.passed and not second.passed
    assert server.num_accepted == 1


def test_aggregate_without_any_accepted_payload_raises():
    server = FedAvgServer(2, ["bank_a"])
    server.receive("not json at all")
    with pytest.raises(ValueError):
        server.aggregate()


# --------------------------------------------------------------------------- #
# 2. DPDP Zero-Leakage Auditor
# --------------------------------------------------------------------------- #
def test_audit_passes_clean_weight_only_payload(auditor):
    raw = payload_to_json(make_payload())
    rep = auditor.audit(raw)
    assert rep.passed and rep.status == "PASS"
    assert rep.pii_leaked == 0 and rep.violations == []
    assert rep.payload_bytes == len(raw.encode("utf-8")) < auditor.max_payload_bytes


def test_audit_accepts_dict_and_bytes_inputs(auditor):
    payload = make_payload()
    assert auditor.audit(payload).passed
    assert auditor.audit(payload_to_json(payload).encode("utf-8")).passed


def test_audit_fails_when_pii_columns_attached(auditor):
    p = make_payload()
    p["customer_id"] = "CUST-A000123"
    p["pan_masked"] = "ABCDE****F"
    rep = auditor.audit(json.dumps(p))
    assert not rep.passed
    assert rep.pii_leaked >= 2
    assert any("unexpected fields" in v for v in rep.violations)


def test_audit_detects_pii_values_hidden_in_allowed_fields(auditor):
    p = make_payload(node_id="bank_a")
    p["node_id"] = "CUST-A000123"
    rep = auditor.audit(json.dumps(p))
    assert not rep.passed and rep.pii_leaked >= 1

    p = make_payload()
    p["weights"][0] = {"pan": "ABCDE1234F"}
    rep = auditor.audit(json.dumps(p))
    assert not rep.passed and rep.pii_leaked >= 2


@pytest.mark.parametrize(
    "value",
    ["ABCDE1234F", "ABCDE****F", "CUST-B004211", "ravi.kumar@example.com", "9876543210", "1234 5678 9012"],
)
def test_audit_pii_pattern_library(auditor, value):
    p = make_payload()
    p["note"] = value
    rep = auditor.audit(json.dumps(p))
    assert not rep.passed
    assert rep.pii_leaked >= 1


def test_audit_fails_oversized_payload(auditor):
    p = make_payload()
    p["weights"] = p["weights"] + [0.123456789] * 500
    rep = auditor.audit(json.dumps(p))
    assert not rep.passed
    assert rep.payload_bytes > auditor.max_payload_bytes
    assert any("too large" in v for v in rep.violations)


def test_audit_fails_embedded_raw_records(auditor, small_data):
    import pandas as pd

    rows = pd.read_csv(small_data["bank_a"], nrows=10, encoding="utf-8").to_dict(orient="records")
    p = make_payload()
    p["records"] = rows
    rep = auditor.audit(json.dumps(p, default=str))
    assert not rep.passed
    assert rep.pii_leaked > 0


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda p: p.pop("bias"), "missing"),
        (lambda p: p.pop("weights"), "missing"),
        (lambda p: p.update(extra=1), "unexpected"),
        (lambda p: p.update(weights=p["weights"][:-1]), "dimension"),
        (lambda p: p.update(weights="oops"), "flat list"),
        (lambda p: p.update(num_samples=True), "integer"),
        (lambda p: p.update(num_samples=0), "range"),
        (lambda p: p.update(num_samples=1.5), "integer"),
        (lambda p: p.update(bias="1.0"), "bias"),
        (lambda p: p.update(node_id="rogue_node"), "registered"),
        (lambda p: p.update(node_id="Bad Id!"), "node_id"),
        (lambda p: p.update(weights=[1e12] * N_FEATURES), "large"),
    ],
)
def test_audit_rejects_schema_and_type_violations(auditor, mutate, needle):
    p = make_payload()
    mutate(p)
    rep = auditor.audit(json.dumps(p))
    assert not rep.passed
    assert any(needle in v for v in rep.violations), rep.violations


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_audit_rejects_non_finite_numbers(auditor, bad):
    p = make_payload()  # swap the first weight for a non-finite JSON literal
    raw = json.dumps(p).replace(str(p["weights"][0]), bad, 1)
    rep = auditor.audit(raw)
    assert not rep.passed
    assert any("NaN/Inf" in v for v in rep.violations)


@pytest.mark.parametrize("raw", ["", "not json", "[1, 2, 3]", "\"just a string\"", "{\"a\": ", "null"])
def test_audit_rejects_malformed_or_non_object_json(auditor, raw):
    assert not auditor.audit(raw).passed


def test_audit_rejects_duplicate_json_keys(auditor):
    p = make_payload()
    raw = payload_to_json(p)[:-1] + ',"bias":0.0}'
    rep = auditor.audit(raw)
    assert not rep.passed
    assert any("duplicate" in v for v in rep.violations)


def test_audit_rejects_invalid_utf8_and_wrong_types(auditor):
    assert not auditor.audit(b"\xff\xfe\x00bad").passed
    assert not auditor.audit(12345).passed  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# 3. NumPy logistic regression model
# --------------------------------------------------------------------------- #
def test_sigmoid_is_stable_for_extreme_inputs():
    with np.errstate(all="raise"):
        out = sigmoid(np.array([-1e6, -50.0, 0.0, 50.0, 1e6]))
    assert out[0] == pytest.approx(0.0, abs=1e-12) and out[2] == 0.5 and out[-1] == pytest.approx(1.0)


def test_model_learns_linearly_separable_problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 4))
    y = (X @ np.array([2.0, -1.5, 0.0, 0.5]) + 0.3 * rng.normal(size=1500) > 0).astype(float)
    model = LogisticRegressionNP(4, seed=1).fit(X, y, epochs=30)
    assert evaluate_model(model, X, y)["roc_auc"] > 0.98
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_l2_regularisation_shrinks_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 3))
    y = (X[:, 0] + 0.5 * rng.normal(size=1000) > 0).astype(float)
    weak = LogisticRegressionNP(3, l2=1e-6, seed=0).fit(X, y, epochs=40)
    strong = LogisticRegressionNP(3, l2=1.0, seed=0).fit(X, y, epochs=40)
    assert np.linalg.norm(strong.w) < 0.6 * np.linalg.norm(weak.w)


def test_get_set_params_roundtrip_and_validation():
    m = LogisticRegressionNP(3)
    m.set_params(np.array([1.0, 2.0, 3.0]), 0.5)
    w, b = m.get_params()
    w[0] = 99.0  # returned arrays are copies
    assert m.w[0] == 1.0 and b == 0.5
    with pytest.raises(ValueError):
        m.set_params(np.zeros(5), 0.0)
    with pytest.raises(ValueError):
        m.fit(np.zeros((4, 2)), np.zeros(4))


def test_warm_start_continues_from_given_parameters():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(600, 3))
    y = (X[:, 1] > 0).astype(float)
    a = LogisticRegressionNP(3, seed=0).fit(X, y, epochs=5)
    b = LogisticRegressionNP(3, seed=0).set_params(*a.get_params())
    b.fit(X, y, epochs=1)
    assert b.loss(X, y) <= a.loss(X, y) + 1e-9


# --------------------------------------------------------------------------- #
# 4. Data + node privacy properties
# --------------------------------------------------------------------------- #
def test_local_csvs_contain_pii_columns_and_global_test_has_all_patterns(small_data):
    for name in (*NODE_IDS, GLOBAL_TEST_ID):
        df = load_dataset(small_data[name])
        for col in PII_COLUMNS:
            assert col in df.columns
    gt = load_dataset(small_data[GLOBAL_TEST_ID])
    assert set(gt[PATTERN_COLUMN]) == {NORMAL, *RISK_PATTERNS}


def test_data_is_non_iid_each_node_sees_exactly_one_risk_pattern(small_data):
    for node_id in NODE_IDS:
        df = load_dataset(small_data[node_id])
        assert set(df[PATTERN_COLUMN]) == {NORMAL, NODE_PATTERN[node_id]}
        assert 0.05 < df["is_risky"].mean() < 0.30


def test_customer_ids_are_unique_within_and_across_datasets(small_data):
    seen = []
    for name in (*NODE_IDS, GLOBAL_TEST_ID):
        ids = load_dataset(small_data[name])["customer_id"].tolist()
        assert len(ids) == len(set(ids))
        seen.extend(ids)
    assert len(seen) == len(set(seen))


def test_pii_columns_are_not_model_features():
    assert not set(PII_COLUMNS) & set(FEATURE_COLUMNS)
    assert len(FEATURE_COLUMNS) == N_FEATURES == 12


def test_generator_is_deterministic(tmp_path):
    a = generate_all(tmp_path / "a", seed=11, n_per_node=300, n_test=400)
    b = generate_all(tmp_path / "b", seed=11, n_per_node=300, n_test=400)
    for name in a:
        assert a[name].read_bytes() == b[name].read_bytes()


def test_exported_payload_is_weights_only_and_contains_no_known_pii(small_data):
    node = LocalNode("bank_a", small_data["bank_a"], seed=1)
    assert set(node.pii_columns_dropped) == set(PII_COLUMNS)
    payload = node.local_update(None, 0.0, epochs=2)
    assert set(payload) == {"node_id", "num_samples", "weights", "bias"}
    assert payload["num_samples"] == node.num_samples == 800
    assert len(payload["weights"]) == N_FEATURES
    text = payload_to_json(payload)
    known = pii_values(load_dataset(small_data["bank_a"]))
    assert sum(text.count(v) for v in known) == 0
    assert DPDPAuditor(expected_dim=N_FEATURES, allowed_nodes=NODE_IDS).audit(text).passed


def test_local_training_starts_from_received_global_model(small_data):
    node = LocalNode("bank_b", small_data["bank_b"], seed=2)
    gw = np.full(N_FEATURES, 0.25)
    payload = node.local_update(gw, 0.1, epochs=0)  # zero epochs -> echo the global model
    assert payload["weights"] == pytest.approx(gw.tolist())
    assert payload["bias"] == pytest.approx(0.1)


# --------------------------------------------------------------------------- #
# 5. Differential privacy (Gaussian noise on exported weights)
# --------------------------------------------------------------------------- #
def test_dp_disabled_is_identity():
    base, trained = np.zeros(4), np.array([1.0, 2.0, 3.0, 4.0])
    out = apply_dp(base, trained, DPConfig(enabled=False), np.random.default_rng(0))
    np.testing.assert_array_equal(out, trained)


def test_dp_clipping_bounds_update_norm_without_noise():
    base, trained = np.zeros(3), np.array([30.0, 40.0, 0.0])  # norm 50
    cfg = DPConfig(enabled=True, clip_norm=5.0, noise_multiplier=0.0)
    out = apply_dp(base, trained, cfg, np.random.default_rng(0))
    assert np.linalg.norm(out - base) == pytest.approx(5.0)
    np.testing.assert_allclose(out, [3.0, 4.0, 0.0])


def test_dp_noise_has_expected_scale():
    cfg = DPConfig(enabled=True, clip_norm=2.0, noise_multiplier=0.5)
    base = np.zeros(20000)
    out = apply_dp(base, base.copy(), cfg, np.random.default_rng(0))
    assert out.std() == pytest.approx(cfg.noise_multiplier * cfg.clip_norm, rel=0.05)


def test_dp_node_payload_differs_from_plain_but_is_seed_reproducible(small_data):
    plain = LocalNode("lender_c", small_data["lender_c"], seed=5).local_update(None, 0.0, 2)
    dp = DPConfig(enabled=True, clip_norm=2.0, noise_multiplier=0.3)
    n1 = LocalNode("lender_c", small_data["lender_c"], dp=dp, seed=5).local_update(None, 0.0, 2)
    n2 = LocalNode("lender_c", small_data["lender_c"], dp=dp, seed=5).local_update(None, 0.0, 2)
    assert n1["weights"] != plain["weights"]
    assert n1 == n2
    assert set(n1) == {"node_id", "num_samples", "weights", "bias"}


def test_dp_config_validation():
    with pytest.raises(ValueError):
        DPConfig(enabled=True, clip_norm=0.0)
    with pytest.raises(ValueError):
        DPConfig(enabled=True, noise_multiplier=-1.0)


# --------------------------------------------------------------------------- #
# 6. Headline claim: federated > siloed on cross-institution risk detection
# --------------------------------------------------------------------------- #
def test_federated_beats_every_siloed_institution_on_roc_auc(sim):
    fed = sim.federated["roc_auc"]
    for node_id, metrics in sim.siloed.items():
        assert fed > metrics["roc_auc"] + 0.10, (node_id, fed, metrics)
    assert fed > 0.85


def test_federated_beats_every_siloed_institution_on_recall_and_f1(sim):
    for node_id, metrics in sim.siloed.items():
        assert sim.federated["recall"] > metrics["recall"] + 0.15, node_id
        assert sim.federated["f1"] > metrics["f1"] + 0.10, node_id


def test_siloed_models_only_catch_their_own_typology(sim):
    for node_id in NODE_IDS:
        rec = sim.pattern_recall[f"{node_id} (siloed)"]
        own = NODE_PATTERN[node_id]
        assert rec[own] > 0.80
        assert all(rec[p] < 0.25 for p in RISK_PATTERNS if p != own)
    fed = sim.pattern_recall["FedGuard (Global)"]
    assert all(fed[p] > 0.55 for p in RISK_PATTERNS)


def test_every_real_payload_passes_audit_with_zero_pii(sim):
    assert len(sim.audit_reports) == sim.config.rounds * len(NODE_IDS)
    assert all(r.passed for _, r in sim.audit_reports)
    assert sim.total_pii_leaked == 0
    assert max(r.payload_bytes for _, r in sim.audit_reports) < 1024


def test_real_pii_values_never_appear_in_exported_artifacts(sim):
    assert sim.pii_scan["files_scanned"] == len(sim.payload_files) > 0
    assert sim.pii_scan["pii_values_checked"] > 0
    assert sim.pii_scan["leaks"] == 0
    for f in sim.payload_files:
        assert set(json.loads(f.read_text(encoding="utf-8"))) == {"node_id", "num_samples", "weights", "bias"}


def test_all_tampered_payloads_are_rejected_and_never_aggregated(sim):
    assert len(sim.negative_controls) >= 3
    assert all(not rep.passed for _, rep in sim.negative_controls)
    assert sim.tampered_accepted == 0
    assert sim.audit_passed


def test_federated_model_tracks_centralised_upper_bound(sim, small_data):
    """FedAvg should be nearly as good as pooling the raw data (which DPDP forbids)."""
    from src.data_gen import split_xy

    nodes = [LocalNode(n, small_data[n], seed=0) for n in NODE_IDS]
    Xp = np.vstack([n._X for n in nodes])
    yp = np.concatenate([n._y for n in nodes])
    Xt, yt = split_xy(load_dataset(sim.config.data_dir / "global_test.csv"))
    pooled = LogisticRegressionNP(N_FEATURES, seed=0).fit(Xp, yp, epochs=40)
    assert sim.federated["roc_auc"] > evaluate_model(pooled, Xt, yt)["roc_auc"] - 0.05


def test_federated_still_beats_siloed_with_differential_privacy(tmp_path):
    cfg = SimulationConfig(
        seed=7, rounds=12, local_epochs=1, n_per_node=1500, n_test=2500,
        dp_noise=0.05, dp_clip=2.0,
        data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts", verbose=False,
    )
    res = run_experiment(cfg)
    assert res.federated["roc_auc"] > res.best_siloed_auc + 0.10
    assert res.audit_passed
