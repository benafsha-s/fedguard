"""FedGuard v2 end-to-end pipeline (importable; ``run_simulation.py`` is the CLI).

    data -> PSI alignment -> siloed baselines -> VFL SplitNN -> calibration
         -> personalization -> rare-event evaluation -> wire audit -> drift sim

Evaluation uses a held-out set of SHARED customers whose three slices are all
visible, so every model (a siloed one that sees one slice, the joint model that
sees all three) is scored on exactly the same customers and labels.
"""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .drift import DriftConfig, DriftResult, run_drift
from .institution import Institution, stratified_split
from .metrics import (OperatingPoint, PlattCalibrator, class_balance, evaluate_operating_point,
                      fixed_threshold_flags, sigmoid, value_aware_flags)
from .model import LogisticRegressionNP
from .personalize import (LocalBook, PersonalizationConfig, PersonalizationReport, ValidationSet,
                          personalize)
from .psi import PSICoordinator, new_master_key, run_psi
from .splitnn import SplitNN, fit_early_stopping
from .vfl_audit import VFLWireAuditor, WireReport
from .vfl_data import (OWN_PATTERN, PARTIES, PARTY_DIMS, PATTERNS, WorldConfig, generate_world,
                       party_matrix, write_world)


@dataclass
class V2Config:
    seed: int = 42
    n_shared: int = 60000
    n_local: int = 30000
    n_test: int = 60000
    fraud_rate: float = 0.009
    review_cost_inr: float = 2500.0
    fpr_budget: float = 0.01
    val_fraction: float = 0.25
    cal_fraction: float = 0.15
    embed_dim: int = 8
    top_hidden: int = 16
    lr: float = 3e-3
    max_epochs: int = 100
    patience: int = 24
    neg_per_pos: int = 50
    party_dropout: float = 0.15
    batch_size: int = 256
    siloed_epochs: int = 30
    personalization: PersonalizationConfig = field(default_factory=PersonalizationConfig)
    run_drift: bool = True
    drift: Optional[DriftConfig] = None
    data_dir: Path = Path("data/v2")
    verbose: bool = True


@dataclass
class PSISummary:
    session_id: str
    set_sizes: Dict[str, int]
    intersection_size: int
    expected_intersection: int
    alignment_errors: int
    unkeyed_hash_matches: int
    transcript_pii_matches: int
    transcript_tokens: int


@dataclass
class V2Result:
    config: V2Config
    class_balance: Dict[str, Dict[str, float]] = field(default_factory=dict)
    models: Dict[str, OperatingPoint] = field(default_factory=dict)
    psi: Optional[PSISummary] = None
    training: Dict[str, object] = field(default_factory=dict)
    personalization: Dict[str, PersonalizationReport] = field(default_factory=dict)
    wire_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    wire_total: Dict[str, float] = field(default_factory=dict)
    negative_controls: List[Tuple[str, WireReport]] = field(default_factory=list)
    drift: Optional[DriftResult] = None
    timings: Dict[str, float] = field(default_factory=dict)

    def negative_transfer_table(self) -> List[Dict[str, object]]:
        """Own-typology vs cross-institution recall at the FPR budget: siloed / global / personalized."""
        rows: List[Dict[str, object]] = []
        for p in PARTIES:
            own = OWN_PATTERN[p]
            others = [q for q in PATTERNS if q != own]
            sets = {
                "siloed": self.models[f"siloed_v1:{p}"].pattern_recall_at_1pct_fpr,
                "global": self.models["vfl_splitnn"].pattern_recall_at_1pct_fpr,
                "personalized": self.models[f"personalized:{p}"].pattern_recall_at_1pct_fpr,
            }
            row: Dict[str, object] = {"party": p, "pattern": own}
            for k, rec in sets.items():
                row[f"own_{k}"] = rec[own]
                row[f"cross_{k}"] = float(np.mean([rec[q] for q in others]))
            rows.append(row)
        return rows

    @property
    def audit_passed(self) -> bool:
        return (
            self.wire_total.get("failed", 1) == 0
            and self.wire_total.get("pii_leaked", 1) == 0
            and self.psi is not None
            and self.psi.alignment_errors == 0
            and self.psi.unkeyed_hash_matches == 0
            and self.psi.transcript_pii_matches == 0
            and bool(self.negative_controls)
            and all(not rep.passed for _, rep in self.negative_controls)
        )


def _build_negative_controls(auditor: VFLWireAuditor, real_pans: List[str], real_tokens: List[str]):
    """Messages a misbehaving institution might try to send; every one must be rejected."""
    wd = auditor.wire_dim
    good = np.zeros((8, wd))
    out: List[Tuple[str, WireReport]] = []
    out.append(("PSI message with raw PANs", auditor.audit_psi_message("bank_a", real_pans[:5], kind="attack")))
    out.append(("PSI from unregistered sender", auditor.audit_psi_message("rogue_node", real_tokens[:5], kind="attack")))
    out.append(("Embedding + customer_id field", auditor.audit_embedding_message(
        {"kind": "embedding", "party": "bank_b", "step": 1, "embedding": good, "customer_id": "CUST-B000001"})))
    out.append(("Embedding with NaN", auditor.audit_embedding_message(
        {"kind": "embedding", "party": "bank_a", "step": 1, "embedding": np.full((8, wd), np.nan)})))
    out.append(("Oversized batch dump", auditor.audit_embedding_message(
        {"kind": "embedding", "party": "bank_a", "step": 1, "embedding": np.zeros((auditor.max_rows + 1, wd))})))
    out.append(("Wrong width (raw features)", auditor.audit_embedding_message(
        {"kind": "embedding", "party": "lender_c", "step": 1, "embedding": np.zeros((8, 5))})))
    return out


def run_v2(cfg: V2Config) -> V2Result:
    say: Callable[[str], None] = print if cfg.verbose else (lambda _m: None)
    res = V2Result(config=cfg)
    clock = time.time()

    def tick(stage: str) -> None:
        nonlocal clock
        res.timings[stage] = time.time() - clock
        clock = time.time()

    # ---- 1. data: every institution gets a DIFFERENT feature slice -------------------
    say("[1/7] Generating vertically partitioned data (different columns per institution, PII included)")
    world = generate_world(WorldConfig(cfg.seed, cfg.n_shared, cfg.n_local, cfg.n_test, cfg.fraud_rate))
    paths = write_world(world, cfg.data_dir)
    test = pd.read_csv(paths["eval_test"], encoding="utf-8")
    master_key = new_master_key(cfg.seed)
    insts = {p: Institution(p, paths[p], master_key, seed=cfg.seed + i) for i, p in enumerate(PARTIES)}
    for p in PARTIES:
        res.class_balance[f"{p}/registry"] = class_balance(insts[p].y_registry)
        res.class_balance[f"{p}/local"] = class_balance(insts[p].y_local)
    res.class_balance["eval_test"] = class_balance(test["is_fraud"].to_numpy())
    for p in PARTIES:
        cb = res.class_balance[f"{p}/registry"]
        say(f"   {p:<9} rows={insts[p].n:<6} columns={len(insts[p].features)} "
            f"fraud rate={cb['prevalence'] * 100:.2f}%  slice: {', '.join(insts[p].features[:2])}, ...")
    tick("data")

    # ---- 2. PSI -----------------------------------------------------------------------
    say("\n[2/7] Private Set Intersection (keyed-hash tokens; no raw ID / PAN leaves any institution)")
    wire_dim = cfg.embed_dim + 1
    auditor = VFLWireAuditor(wire_dim, max_rows=max(2 * cfg.batch_size, 1024))
    session = f"fedguard-session-{cfg.seed}"
    psi = run_psi([insts[p].psi for p in PARTIES], session, PSICoordinator(auditor))
    for p in PARTIES:
        insts[p].set_alignment(psi.indices[p])
    fraud_tokens = set()
    for p in PARTIES:
        toks = insts[p].registry_tokens()
        if not auditor.audit_psi_message(p, toks, kind="registry").passed:
            raise RuntimeError(f"registry feed from {p} failed the wire audit")
        fraud_tokens.update(toks)
    y_reg = np.array([t in fraud_tokens for t in psi.intersection_tokens], dtype=float)

    pans = {p: world.institutions[p]["pan"].to_numpy() for p in PARTIES}
    misaligned = int(sum(
        np.any(pans[PARTIES[0]][psi.indices[PARTIES[0]]] != pans[p][psi.indices[p]]) for p in PARTIES[1:]))
    all_pans = sorted({x for p in PARTIES for x in pans[p]})
    unkeyed = {hashlib.sha256(x.encode()).hexdigest()[:32] for x in all_pans}
    transcript = [t for toks in psi.transcript.values() for t in toks]
    pan_re = re.compile(r"[A-Z]{5}[0-9]{4}[A-Z]|CUST-[A-Z]?[0-9]{4,}")
    res.psi = PSISummary(
        session_id=session, set_sizes=dict(psi.set_sizes), intersection_size=psi.size,
        expected_intersection=cfg.n_shared, alignment_errors=misaligned,
        unkeyed_hash_matches=len(unkeyed & set(transcript)),
        transcript_pii_matches=len(set(all_pans) & set(transcript)) + len(pan_re.findall(" ".join(transcript))),
        transcript_tokens=len(transcript))
    say(f"   set sizes {psi.set_sizes} -> intersection {psi.size} customers "
        f"(expected {cfg.n_shared}); misaligned rows: {misaligned}")

    rng = np.random.default_rng([cfg.seed, 3])
    tr, va = stratified_split(y_reg, cfg.val_fraction, rng)
    aligned = {p: insts[p].X[psi.indices[p]] for p in PARTIES}
    Xtr = {p: aligned[p][tr] for p in PARTIES}
    Xva = {p: aligned[p][va] for p in PARTIES}
    for p in PARTIES:
        insts[p].prepare_splits(holdout_rows=psi.indices[p][va], cal_fraction=cfg.cal_fraction)
    tick("psi")

    Xt = {p: party_matrix(test, p) for p in PARTIES}
    y_t = test["is_fraud"].to_numpy(int)
    pat_t = test["pattern"].to_numpy()
    val_t = test["txn_value_inr"].to_numpy(float)
    C = cfg.review_cost_inr

    def evaluate(name: str, policy: str, score: np.ndarray, flags: np.ndarray) -> OperatingPoint:
        return evaluate_operating_point(name, policy, y_t, score, flags, val_t, pat_t, C, cfg.fpr_budget)

    # ---- 3. siloed baselines (v1-style) --------------------------------------------------
    say(f"\n[3/7] Siloed baselines: each institution alone, own slice, own-channel labels ({cfg.siloed_epochs} epochs)")
    specialists: Dict[str, LogisticRegressionNP] = {}
    for p in PARTIES:
        inst = insts[p]
        spec = inst.fit_specialist(cfg.siloed_epochs)
        specialists[p] = spec
        s_t = spec.decision_function(Xt[p])
        res.models[f"siloed_v1:{p}"] = evaluate(f"{p} siloed v1", "fixed thr 0.5", s_t,
                                                fixed_threshold_flags(sigmoid(s_t), 0.5))
        cal = PlattCalibrator().fit(spec.decision_function(inst.X[inst.cal_rows]), inst.y_local[inst.cal_rows])
        flags = value_aware_flags(cal.predict_proba(s_t), val_t, C)
        res.models[f"siloed_cal:{p}"] = evaluate(f"{p} siloed+calibrated", "value-aware", s_t, flags)
    tick("siloed")

    # ---- 4. linear VFL (ablation) and SplitNN -----------------------------------------------
    say("\n[4/7] Vertical FL: linear ablation, then SplitNN (non-linear), trained on PSI-aligned customers only")
    cat = lambda X: np.hstack([X[p] for p in PARTIES])  # noqa: E731
    lin = LogisticRegressionNP(sum(PARTY_DIMS.values()), seed=cfg.seed).fit(cat(Xtr), y_reg[tr], epochs=30)
    cal_lin = PlattCalibrator().fit(lin.decision_function(cat(Xva)), y_reg[va])
    s_lin = lin.decision_function(cat(Xt))
    res.models["vfl_linear"] = evaluate("VFL linear (ablation)", "value-aware", s_lin,
                                        value_aware_flags(cal_lin.predict_proba(s_lin), val_t, C))

    net = SplitNN(PARTY_DIMS, cfg.embed_dim, cfg.top_hidden, cfg.lr, seed=cfg.seed)
    info = fit_early_stopping(net, Xtr, y_reg[tr], Xva, y_reg[va], max_epochs=cfg.max_epochs,
                              patience=cfg.patience, wire=auditor.embedding_hook(),
                              batch_size=cfg.batch_size, neg_per_pos=cfg.neg_per_pos,
                              party_dropout=cfg.party_dropout)
    info.update(train_rows=int(len(tr)), train_positives=int(y_reg[tr].sum()),
                val_rows=int(len(va)), val_positives=int(y_reg[va].sum()))
    res.training = info
    cal_g = PlattCalibrator().fit(net.predict_logit(Xva), y_reg[va])
    g_t = net.predict_logit(Xt)
    res.models["vfl_splitnn"] = evaluate("VFL SplitNN (global)", "value-aware", g_t,
                                         value_aware_flags(cal_g.predict_proba(g_t), val_t, C))
    say(f"   SplitNN: {info['train_positives']} training positives, best epoch {info['best_epoch']}, "
        f"val PR-AUC {info['best_val_pr_auc']:.3f}")
    tick("vfl")

    # ---- 5. personalization ------------------------------------------------------------------
    say("\n[5/7] Personalization: local fine-tuning on each institution's full book + recall-floor blend")
    hook = auditor.embedding_hook()
    n_parties = len(PARTIES)
    for i, p in enumerate(PARTIES):
        inst = insts[p]
        loc = inst.local_only_rows
        Xs_book = {q: np.vstack([Xtr[q], inst.X[loc] if q == p else np.zeros((len(loc), PARTY_DIMS[q]))])
                   for q in PARTIES}
        present = np.vstack([np.ones((len(tr), n_parties), bool),
                             np.tile(np.array([q == p for q in PARTIES]), (len(loc), 1))])
        book = LocalBook(Xs_book, present, np.concatenate([y_reg[tr], inst.y_registry[loc]]))
        val = ValidationSet(Xva, y_reg[va], inst.y_local[psi.indices[p][va]])
        pm, rep = personalize(net, p, specialists[p], book, val, cfg.personalization, wire=hook,
                              seed=cfg.seed + 20 + i)
        res.personalization[p] = rep
        cal_p = PlattCalibrator().fit(pm.logit(Xva), y_reg[va])
        s_p = pm.logit(Xt)
        res.models[f"personalized:{p}"] = evaluate(f"{p} VFL+personalized", "value-aware", s_p,
                                                   value_aware_flags(cal_p.predict_proba(s_p), val_t, C))
        say(f"   {p:<9} fine-tune {'kept' if rep.finetune_accepted else 'rolled back'} "
            f"(epoch {rep.finetune_epoch}), blend lambda={rep.lam:.2f}, "
            f"own-recall floor {'met' if rep.floor_met else 'NOT met'} on validation")
    tick("personalization")

    # ---- 6. wire audit ---------------------------------------------------------------------
    for kind, st in auditor.stats.items():
        res.wire_stats[kind] = dict(messages=st.messages, passed=st.passed, failed=st.failed,
                                    max_bytes=st.max_bytes, pii_leaked=st.pii_leaked)
    tot = auditor.total()
    res.wire_total = dict(messages=tot.messages, passed=tot.passed, failed=tot.failed,
                          max_bytes=tot.max_bytes, pii_leaked=tot.pii_leaked,
                          total_bytes=tot.total_bytes)
    attack_auditor = VFLWireAuditor(wire_dim, max_rows=auditor.max_rows)
    res.negative_controls = _build_negative_controls(attack_auditor, all_pans[:5], transcript[:5])
    tick("audit")

    # ---- 7. drift / delayed labels -------------------------------------------------------------
    if cfg.run_drift:
        say("\n[6/7] Delayed labels + concept drift simulation (see report below)")
        dcfg = cfg.drift or DriftConfig(seed=cfg.seed)
        res.drift = run_drift(dcfg)
    tick("drift")
    return res
