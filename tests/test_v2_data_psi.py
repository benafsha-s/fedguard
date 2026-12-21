"""Vertical data partitioning, realistic class imbalance in the generator, and PSI alignment."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from src.psi import (PSICoordinator, PSIParty, TOKEN_RE, canonicalize_id, derive_session_key,
                     new_master_key, run_psi, tokenize)
from src.vfl_audit import VFLWireAuditor
from src.vfl_data import (ALL_FEATURES, FEATURE_SPECS, LAYERING, MULE_HOP, NORMAL, OWN_PATTERN,
                          PARTIES, PARTY_DIMS, REALISTIC_FRAUD_RATE, SMURFING, THIN_FILE, WorldConfig,
                          draw_population, generate_events, generate_world, party_features, party_matrix,
                          write_world)

PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")


# --------------------------------------------------------------------------- vertical partition
def test_every_institution_holds_different_columns(world):
    feature_sets = {p: set(party_features(p)) for p in PARTIES}
    for a in PARTIES:
        for b in PARTIES:
            if a != b:
                assert not feature_sets[a] & feature_sets[b]
    assert sum(PARTY_DIMS.values()) == len(ALL_FEATURES) == len(FEATURE_SPECS) == 15
    for p in PARTIES:
        cols = set(world.institutions[p].columns)
        assert feature_sets[p] <= cols
        for q in PARTIES:
            if q != p:
                assert not feature_sets[q] & cols, f"{p} must not hold {q}'s features"


def test_institution_tables_carry_pii_and_labels_but_test_table_is_harness_only(world):
    for p in PARTIES:
        df = world.institutions[p]
        assert {"customer_id", "pan", "fraud_local", "fraud_registry", "txn_value_inr"} <= set(df.columns)
        assert df["pan"].map(lambda x: bool(PAN_RE.match(x))).all()
        assert "pattern" not in df.columns  # an institution does not know the typology of others
    assert {"pattern", "is_fraud"} <= set(world.eval_test.columns)
    assert set(ALL_FEATURES) <= set(world.eval_test.columns)


def test_same_person_has_different_customer_ids_but_the_same_pan(world):
    a, b = world.institutions["bank_a"], world.institutions["bank_b"]
    shared = set(world.shared_truth["pan"])
    a_sh = a[a["pan"].isin(shared)].set_index("pan")
    b_sh = b[b["pan"].isin(shared)].set_index("pan")
    common = a_sh.index.intersection(b_sh.index)
    assert len(common) == len(shared)
    assert (a_sh.loc[common, "customer_id"].str[:6] == "CUST-A").all()
    assert (b_sh.loc[common, "customer_id"].str[:6] == "CUST-B").all()


def test_overlap_structure_and_shuffled_row_order(world):
    cfg = world.config
    pans = {p: world.institutions[p]["pan"].to_numpy() for p in PARTIES}
    shared = set(world.shared_truth["pan"])
    inter = set(pans["bank_a"]) & set(pans["bank_b"]) & set(pans["lender_c"])
    assert inter == shared and len(shared) == cfg.n_shared
    for p in PARTIES:
        assert len(pans[p]) == cfg.n_shared + cfg.n_local == len(set(pans[p]))
    # local-only customers are really local-only
    only_a = set(pans["bank_a"]) - shared
    assert not only_a & set(pans["bank_b"]) and not only_a & set(pans["lender_c"])
    # row order must differ so alignment is not accidental
    common = [x for x in pans["bank_a"] if x in shared][:200]
    assert common != [x for x in pans["bank_b"] if x in shared][:200]


def test_each_institution_only_labels_its_own_typology(world):
    truth = world.shared_truth.set_index("pan")["pattern"]
    for p in PARTIES:
        df = world.institutions[p]
        sh = df[df["pan"].isin(truth.index)]
        pats = truth.loc[sh["pan"]].to_numpy()
        assert set(pats[sh["fraud_local"].to_numpy() == 1]) == {OWN_PATTERN[p]}
        # the registry sees every typology (incl. layering, which no institution sees alone)
        assert set(pats[sh["fraud_registry"].to_numpy() == 1]) == {SMURFING, MULE_HOP, THIN_FILE, LAYERING}
        assert (sh.loc[pats == LAYERING, "fraud_local"] == 0).all()


# --------------------------------------------------------------------------- class imbalance
def test_default_fraud_rate_is_in_the_realistic_band():
    lo, hi = REALISTIC_FRAUD_RATE
    assert lo <= WorldConfig().fraud_rate <= hi == 0.010


@pytest.mark.parametrize("rate", [0.005, 0.0075, 0.01])
def test_generated_fraud_prevalence_matches_requested_rate(rate):
    w = generate_world(WorldConfig(seed=2, n_shared=2000, n_local=500, n_test=20000, fraud_rate=rate))
    assert w.eval_test["is_fraud"].mean() == pytest.approx(rate, abs=0.0006)
    assert w.institutions["bank_a"]["fraud_registry"].mean() < 0.012  # rare in every institution's book


@pytest.mark.parametrize("bad", [0.0, -0.1, 0.2, 0.5])
def test_world_config_rejects_unrealistic_rates(bad):
    with pytest.raises(ValueError):
        WorldConfig(fraud_rate=bad)


def test_exact_stratified_counts_not_bernoulli(world):
    cfg = world.config
    n_pos = int(world.eval_test["is_fraud"].sum())
    assert abs(n_pos - cfg.n_test * cfg.fraud_rate) <= 2
    other = generate_world(WorldConfig(seed=99, n_shared=3000, n_local=1500, n_test=4000, fraud_rate=0.01))
    assert int(other.eval_test["is_fraud"].sum()) == n_pos  # rare events are stratified, not Bernoulli
    assert set(world.eval_test["pattern"]) == {NORMAL, SMURFING, MULE_HOP, THIN_FILE, LAYERING}


# --------------------------------------------------------------------------- feature realism / drift regime
def test_layering_is_only_moderately_elevated_in_every_slice(world):
    te = world.eval_test
    lay = te["pattern"] == LAYERING
    for p in PARTIES:
        z = party_matrix(te, p)
        activity = [i for i, s in enumerate(f for f in FEATURE_SPECS if f.party == p) if s.kind == "activity"]
        lift = z[lay.to_numpy()][:, activity].mean() - z[(te["pattern"] == NORMAL).to_numpy()][:, activity].mean()
        assert 0.3 < lift < 1.6, (p, lift)


def test_drifted_regime_changes_only_smurfing_and_mule_customers():
    rng = np.random.default_rng(0)
    n = 40000
    pats = np.array([SMURFING] * 2000 + [MULE_HOP] * 2000 + [THIN_FILE] * 2000 + [LAYERING] * 2000
                    + [NORMAL] * (n - 8000), dtype=object)
    base = draw_population(np.random.default_rng(1), pats, "baseline")
    drift = draw_population(np.random.default_rng(1), pats, "drifted")
    sm, mu, th, la = (pats == SMURFING), (pats == MULE_HOP), (pats == THIN_FILE), (pats == LAYERING)
    # structuring signature flips: amounts become MORE variable, funds dwell LONGER
    assert drift["bank_a"].loc[sm, "amount_cv"].mean() > base["bank_a"].loc[sm, "amount_cv"].mean() + 0.8
    assert drift["bank_b"].loc[mu, "avg_dwell_time_hours"].mean() > base["bank_b"].loc[mu, "avg_dwell_time_hours"].mean() + 80
    for party in PARTIES:  # typologies that do not drift are bit-for-bit unchanged
        for mask in (th, la):
            assert drift[party][mask].equals(base[party][mask])
    with pytest.raises(ValueError):
        draw_population(rng, pats[:10], "nonsense")


def test_event_batches_have_all_slices_and_realistic_rate():
    ev = generate_events(np.random.default_rng(3), 20000, 0.009, "baseline")
    assert set(ev.Xs) == set(PARTIES) and all(ev.Xs[p].shape == (20000, PARTY_DIMS[p]) for p in PARTIES)
    assert ev.y.mean() == pytest.approx(0.009, abs=0.0005)


def test_write_world_roundtrip_is_utf8_csv(world, tmp_path):
    paths = write_world(world, tmp_path)
    assert set(paths) == {*PARTIES, "eval_test"}
    for path in paths.values():
        assert path.read_bytes().decode("utf-8").isascii()


# --------------------------------------------------------------------------- PSI
def _parties(sets, key):
    return [PSIParty(name, ids, key) for name, ids in sets.items()]


def test_psi_finds_exact_intersection_and_consistent_order():
    key = new_master_key(1)
    sets = {"bank_a": ["P1", "P2", "P3", "P4", "P5"], "bank_b": ["P8", "P3", "P4", "P5", "P6"],
            "lender_c": ["P4", "P9", "P5", "P3", "P0"]}
    parties = _parties(sets, key)
    res = run_psi(parties, "s1")
    assert res.size == 3 == len(res.intersection_tokens)
    assert res.intersection_tokens == sorted(res.intersection_tokens)
    for name, ids in sets.items():
        aligned = [ids[i] for i in res.indices[name]]
        assert sorted(aligned) == ["P3", "P4", "P5"]
    columns = [[sets[n][i] for i in res.indices[n]] for n in sets]
    assert columns[0] == columns[1] == columns[2]  # same person on the same row at every institution


def test_psi_on_the_full_world_aligns_every_shared_customer(world):
    key = new_master_key(7)
    parties = [PSIParty(p, world.institutions[p]["pan"].tolist(), key) for p in PARTIES]
    res = run_psi(parties, "world-session")
    assert res.size == world.config.n_shared
    pans = {p: world.institutions[p]["pan"].to_numpy() for p in PARTIES}
    ref = pans["bank_a"][res.indices["bank_a"]]
    for p in PARTIES[1:]:
        assert (pans[p][res.indices[p]] == ref).all()
    assert set(ref) == set(world.shared_truth["pan"])
    assert res.set_sizes == {p: len(pans[p]) for p in PARTIES}


def test_psi_is_case_and_whitespace_insensitive():
    key = new_master_key(2)
    res = run_psi(_parties({"a": [" abcde1234f ", "ZZZZZ0000Z"], "b": ["ABCDE1234F"]}, key), "s")
    assert res.size == 1 and canonicalize_id(" abcde1234f ") == "ABCDE1234F"


def test_psi_disjoint_sets_give_empty_intersection():
    res = run_psi(_parties({"a": ["X1", "X2"], "b": ["Y1", "Y2"]}, new_master_key(3)), "s")
    assert res.size == 0 and all(len(v) == 0 for v in res.indices.values())


def test_tokens_hide_the_identifier(world):
    key = new_master_key(4)
    pans = world.institutions["bank_a"]["pan"].tolist()[:500]
    toks = tokenize(pans, derive_session_key(key, "s"))
    assert all(TOKEN_RE.match(t) for t in toks)
    assert not set(toks) & set(pans)
    assert len(set(toks)) == len(toks)
    assert all(pan.lower() not in t for pan, t in zip(pans, toks))


def test_keyed_hash_resists_the_dictionary_attack_that_breaks_plain_hashing(world):
    pans = world.institutions["bank_a"]["pan"].tolist()[:300]
    key = new_master_key(5)
    keyed = set(tokenize(pans, derive_session_key(key, "s")))
    plain = {hashlib.sha256(p.encode()).hexdigest()[:32] for p in pans}
    guesses = {hashlib.sha256(p.encode()).hexdigest()[:32] for p in pans}  # attacker hashes candidate PANs
    assert len(guesses & plain) == 300  # unkeyed hashing: every PAN is recovered
    assert len(guesses & keyed) == 0  # keyed hashing: nothing is recovered without the key


def test_sessions_are_unlinkable_and_wrong_key_cannot_join():
    key = new_master_key(6)
    ids = [f"ID{i}" for i in range(50)]
    t1 = tokenize(ids, derive_session_key(key, "monday"))
    t2 = tokenize(ids, derive_session_key(key, "tuesday"))
    assert not set(t1) & set(t2)
    intruder = PSIParty("intruder", ids, new_master_key(99))
    honest = PSIParty("bank_a", ids, key)
    assert run_psi([honest, intruder], "monday").size == 0


def test_psi_party_validations():
    key = new_master_key(8)
    with pytest.raises(ValueError):
        PSIParty("a", ["X", "X"], key).blinded_set("s")
    with pytest.raises(ValueError):
        PSIParty("a", ["X", " x "], key).blinded_set("s")  # duplicates after canonicalisation
    p = PSIParty("a", ["X"], key)
    with pytest.raises(RuntimeError):
        p.align([])
    p.blinded_set("s")
    with pytest.raises(ValueError):
        p.align(["0" * 32])
    with pytest.raises(ValueError):
        PSICoordinator().intersect()


def test_coordinator_with_auditor_rejects_raw_identifiers():
    auditor = VFLWireAuditor(wire_dim=9)
    coord = PSICoordinator(auditor)
    with pytest.raises(ValueError):
        coord.receive("bank_a", ["ABCDE1234F", "FGHIJ5678K"])
    coord.receive("bank_a", tokenize(["ABCDE1234F"], new_master_key(1)))  # tokens are fine
    assert auditor.stats["psi"].passed == 1 and auditor.stats["psi"].failed == 1


def test_tokens_for_rows_maps_back_to_the_same_tokens():
    key = new_master_key(9)
    p = PSIParty("a", ["A1", "B2", "C3"], key)
    toks = p.blinded_set("s")
    assert p.tokens_for_rows([2, 0]) == [toks[2], toks[0]]
