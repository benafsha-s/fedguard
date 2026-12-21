"""v2 DPDP wire auditor, institution privacy, and end-to-end pipeline guarantees."""
from __future__ import annotations

import numpy as np
import pytest

import run_simulation
from src.institution import Institution, stratified_split
from src.psi import new_master_key, tokenize
from src.vfl_audit import VFLWireAuditor, WireViolation
from src.vfl_data import PARTIES, REALISTIC_FRAUD_RATE, write_world

WD = 9


def good_msg(party="bank_a", rows=16, step=3):
    return {"kind": "embedding", "party": party, "step": step, "embedding": np.random.default_rng(0).normal(size=(rows, WD))}


@pytest.fixture()
def auditor():
    return VFLWireAuditor(WD, max_rows=64)


# --------------------------------------------------------------------------- embedding messages
def test_clean_embedding_message_passes_and_bytes_are_accounted(auditor):
    msg = good_msg()
    rep = auditor.audit_embedding_message(msg)
    assert rep.passed and rep.pii_leaked == 0 and rep.payload_bytes == msg["embedding"].nbytes
    assert auditor.stats["embedding"].passed == 1


@pytest.mark.parametrize("mutate, needle", [
    (lambda m: m.update(customer_id="CUST-A000001"), "unexpected fields"),
    (lambda m: m.update(pan="ABCDE1234F"), "unexpected fields"),
    (lambda m: m.update(labels=[1, 0]), "unexpected fields"),
    (lambda m: m.pop("step"), "missing"),
    (lambda m: m.update(kind="weights"), "kind"),
    (lambda m: m.update(party="rogue"), "registered"),
    (lambda m: m.update(step=-1), "step"),
    (lambda m: m.update(step=True), "step"),
    (lambda m: m.update(step="3"), "step"),
    (lambda m: m.update(embedding=[[0.1] * WD]), "2-D float array"),
    (lambda m: m.update(embedding=np.zeros(WD)), "2-D float array"),
    (lambda m: m.update(embedding=np.zeros((4, WD), dtype=int)), "2-D float array"),
    (lambda m: m.update(embedding=np.zeros((4, WD - 1))), "width"),
    (lambda m: m.update(embedding=np.zeros((65, WD))), "batch too large"),
    (lambda m: m.update(embedding=np.full((4, WD), np.inf)), "NaN/Inf"),
    (lambda m: m.update(embedding=np.full((4, WD), 1e9)), "magnitude"),
])
def test_embedding_message_violations_are_rejected(auditor, mutate, needle):
    msg = good_msg()
    mutate(msg)
    rep = auditor.audit_embedding_message(msg)
    assert not rep.passed and any(needle in v for v in rep.violations), rep.violations


def test_pii_in_any_field_is_counted(auditor):
    rep = auditor.audit_embedding_message({**good_msg(), "customer_id": "CUST-A000001", "note": "ABCDE1234F"})
    assert not rep.passed and rep.pii_leaked >= 3
    rep = auditor.audit_embedding_message({**good_msg(), "party": "ravi@example.com"})
    assert not rep.passed and rep.pii_leaked >= 1
    assert not auditor.audit_embedding_message("not a mapping").passed  # type: ignore[arg-type]


def test_training_hook_blocks_bad_messages_and_counts_good_ones(auditor):
    hook = auditor.embedding_hook()
    hook("bank_a", 0, np.zeros((8, WD)))
    with pytest.raises(WireViolation):
        hook("bank_a", 1, np.zeros((8, WD + 3)))  # raw-feature-sized / wrong width
    with pytest.raises(WireViolation):
        hook("rogue", 2, np.zeros((8, WD)))
    st = auditor.stats["embedding"]
    assert (st.messages, st.passed, st.failed) == (3, 1, 2)
    assert auditor.total().failed == 2


# --------------------------------------------------------------------------- PSI / registry messages
def test_psi_tokens_pass_and_raw_identifiers_fail(auditor):
    toks = tokenize(["ABCDE1234F", "FGHIJ5678K"], new_master_key(1))
    assert auditor.audit_psi_message("bank_a", toks).passed
    for bad in (["ABCDE1234F"], ["ABCDE****F"], ["CUST-A000123"], ["x@y.com"], ["9876543210"], ["1234 5678 9012"]):
        rep = auditor.audit_psi_message("bank_a", bad)
        assert not rep.passed and rep.pii_leaked >= 1, bad


@pytest.mark.parametrize("tokens", [
    ["A" * 32],  # upper-case hex is not the agreed format
    ["0" * 31], ["0" * 33], [123], [None], "0" * 32, [("0" * 32)] * 2,
])
def test_malformed_or_duplicate_tokens_are_rejected(auditor, tokens):
    assert not auditor.audit_psi_message("bank_a", tokens).passed


def test_psi_sender_must_be_registered_and_size_is_bounded():
    small = VFLWireAuditor(WD, max_tokens=3)
    toks = tokenize([f"ID{i}" for i in range(5)], new_master_key(2))
    assert not small.audit_psi_message("bank_a", toks).passed
    assert not small.audit_psi_message("rogue", toks[:2]).passed
    assert small.audit_psi_message("lender_c", toks[:2], kind="registry").passed
    assert small.stats["registry"].passed == 1


# --------------------------------------------------------------------------- institutions
def test_institution_keeps_no_identifier_and_only_numeric_arrays(world, tmp_path):
    paths = write_world(world, tmp_path)
    inst = Institution("bank_b", paths["bank_b"], new_master_key(3))
    assert inst.pii_columns_dropped == ("customer_id", "pan")
    assert not hasattr(inst, "pan") and not hasattr(inst, "customer_id")
    for name, val in vars(inst).items():
        if isinstance(val, np.ndarray):
            assert np.issubdtype(val.dtype, np.number) or name == "shared_rows", name
    toks = inst.registry_tokens() if inst.shared_rows is not None else None
    assert toks is None  # PSI has not run: tokens only exist after blinded_set()
    inst.psi.blinded_set("s")
    assert len(inst.registry_tokens()) == int(inst.y_registry.sum())


def test_stratified_split_keeps_both_classes_and_is_disjoint():
    y = np.r_[np.zeros(950), np.ones(50)]
    tr, ho = stratified_split(y, 0.25, np.random.default_rng(0))
    assert not set(tr) & set(ho) and len(tr) + len(ho) == 1000
    assert abs(y[ho].sum() - 0.25 * 50) <= 1 and abs(len(ho) - 250) <= 1  # 25% of EACH class


def test_institution_splits_exclude_the_shared_validation_rows(world, tmp_path):
    paths = write_world(world, tmp_path)
    inst = Institution("lender_c", paths["lender_c"], new_master_key(4))
    with pytest.raises(RuntimeError):
        inst.fit_specialist()
    with pytest.raises(RuntimeError):
        _ = inst.local_only_rows
    holdout = np.arange(0, 600)
    inst.prepare_splits(holdout)
    assert not set(inst.train_rows) & set(holdout) and not set(inst.cal_rows) & set(holdout)
    assert not set(inst.train_rows) & set(inst.cal_rows)
    assert inst.fit_specialist(epochs=2).n_features == 5


# --------------------------------------------------------------------------- end to end
def test_psi_alignment_in_the_pipeline_is_exact_and_leaks_nothing(v2):
    psi = v2.psi
    assert psi.intersection_size == psi.expected_intersection == v2.config.n_shared
    assert psi.alignment_errors == 0
    assert psi.transcript_pii_matches == 0 and psi.unkeyed_hash_matches == 0
    assert set(psi.set_sizes.values()) == {v2.config.n_shared + v2.config.n_local}
    assert psi.transcript_tokens == 3 * (v2.config.n_shared + v2.config.n_local)


def test_every_wire_message_passes_and_no_pii_leaks(v2):
    assert v2.wire_total["failed"] == 0 and v2.wire_total["pii_leaked"] == 0
    assert v2.wire_stats["psi"]["messages"] == 3 and v2.wire_stats["registry"]["messages"] == 3
    assert v2.wire_stats["embedding"]["messages"] > 1000
    assert v2.wire_total["max_bytes"] > 0 and v2.wire_total["total_bytes"] > 0
    assert v2.audit_passed


def test_all_negative_controls_are_rejected(v2):
    assert len(v2.negative_controls) == 6
    assert all(not rep.passed for _, rep in v2.negative_controls)
    assert any(rep.pii_leaked > 0 for _, rep in v2.negative_controls)


def test_joint_model_trains_only_on_the_psi_intersection(v2):
    t = v2.training
    assert t["train_rows"] + t["val_rows"] == v2.config.n_shared
    assert t["train_positives"] > 100


def test_test_set_prevalence_is_in_the_realistic_band(v2):
    cb = v2.class_balance["eval_test"]
    lo, hi = REALISTIC_FRAUD_RATE
    assert lo <= cb["prevalence"] <= hi + 1e-9
    assert cb["imbalance_ratio"] >= 99
    for p in PARTIES:
        assert v2.class_balance[f"{p}/registry"]["prevalence"] < 0.012


def test_vfl_splitnn_beats_siloed_and_linear_vfl_on_pr_auc(v2):
    best_siloed = max(v2.models[f"siloed_v1:{p}"].pr_auc for p in PARTIES)
    net, lin = v2.models["vfl_splitnn"], v2.models["vfl_linear"]
    assert net.pr_auc > 1.5 * best_siloed
    assert net.pr_auc > lin.pr_auc + 0.15  # the non-linear gain
    assert net.roc_auc > 0.9 and net.roc_auc > lin.roc_auc
    assert net.pr_auc > 20 * v2.class_balance["eval_test"]["prevalence"]  # far above a random scorer


def test_value_aware_calibrated_alerts_beat_the_fixed_half_threshold(v2):
    fpr_v1 = np.mean([v2.models[f"siloed_v1:{p}"].fpr for p in PARTIES])
    fpr_cal = np.mean([v2.models[f"siloed_cal:{p}"].fpr for p in PARTIES])
    net_v1 = np.mean([v2.models[f"siloed_v1:{p}"].net_savings_inr for p in PARTIES])
    net_cal = np.mean([v2.models[f"siloed_cal:{p}"].net_savings_inr for p in PARTIES])
    assert fpr_cal < 0.5 * fpr_v1  # same models, same ranking, far fewer false alarms
    assert net_cal > net_v1
    for p in PARTIES:  # identical ranking => identical ROC/PR-AUC, only the policy differs
        assert v2.models[f"siloed_cal:{p}"].pr_auc == v2.models[f"siloed_v1:{p}"].pr_auc


def test_vfl_operating_point_is_operationally_sane(v2):
    m = v2.models["vfl_splitnn"]
    assert m.fpr < 0.04 and m.recall > 0.4 and m.value_recall >= m.recall - 0.05
    assert m.net_savings_inr > max(v2.models[f"siloed_cal:{p}"].net_savings_inr for p in PARTIES)


# --------------------------------------------------------------------------- CLI and report
def test_report_is_ascii_only_and_has_every_required_section(v2):
    text = v2.report_text  # type: ignore[attr-defined]
    assert text.isascii()
    for needle in ("ROC-AUC", "PR-AUC", "FPR", "Recall by fraud typology", "FIXED 1% false-positive rate",
                   "NEGATIVE-TRANSFER CHECK", "WHERE THE GAINS COME FROM", "DELAYED LABELS + CONCEPT DRIFT",
                   "DPDP ZERO-LEAKAGE WIRE AUDIT", "DPDP AUDIT VERDICT: PASS", "siloed v1", "VFL + personalized"):
        assert needle in text, needle


def test_cli_argument_parsing():
    cfg = run_simulation.parse_args(["--quick", "--seed", "3", "--no-drift", "--review-cost", "1000",
                                     "--label-delay", "20", "--drift-day", "50", "--fraud-rate", "0.006"])
    assert (cfg.n_shared, cfg.n_local, cfg.n_test) == (24000, 12000, 30000)
    assert cfg.seed == 3 and not cfg.run_drift and cfg.review_cost_inr == 1000.0 and cfg.fraud_rate == 0.006
    assert cfg.drift.label_delay_days == 20 and cfg.drift.drift_day == 50
    full = run_simulation.parse_args([])
    assert (full.n_shared, full.n_local, full.n_test) == (60000, 30000, 60000) and full.run_drift
    assert REALISTIC_FRAUD_RATE[0] <= full.fraud_rate <= REALISTIC_FRAUD_RATE[1]


def test_cli_main_runs_end_to_end_and_exits_zero(tmp_path, capsys):
    code = run_simulation.main(["--quick", "--no-drift", "--n-shared", "16000", "--n-local", "8000",
                                "--n-test", "20000", "--data-dir", str(tmp_path / "d")])
    out = capsys.readouterr().out
    assert code == 0 and out.isascii()
    assert "DPDP AUDIT VERDICT: PASS" in out and "DELAYED LABELS" not in out
    assert (tmp_path / "d" / "bank_a.csv").exists() and (tmp_path / "d" / "eval_test.csv").exists()
