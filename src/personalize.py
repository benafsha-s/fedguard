"""Per-institution personalization of the global VFL model (fixes negative transfer).

Why it is needed. A joint model must spend ONE false-positive budget across all
typologies, and it learns from the small PSI intersection only. Measured at the
same FPR, it therefore catches fewer of an institution's OWN-typology cases than
that institution's local specialist does. Joining the federation should not
cost a bank recall on the fraud it is best placed to see.

Step 1 - local fine-tuning (FedProx-style). The institution copies the global
    model and fine-tunes ONLY its own encoder and the top model on its FULL book
    (shared customers + local-only customers that never entered the PSI
    intersection), pulled back toward the global parameters by a proximal
    penalty. Other institutions' encoders stay frozen; customers they do not
    know are handled through the learned default embeddings. A no-regret gate
    keeps the result only if validation PR-AUC improves.

Step 2 - recall-floor blending. The personalized score is

        logit_k(x) = g_k(x) + lambda_k * s_k(x_k)

    where ``g_k`` is the (fine-tuned) VFL logit and ``s_k`` the institution's
    local specialist (its own-slice model). ``lambda_k`` is the SMALLEST value on
    a grid whose own-typology recall on held-out shared customers, at a fixed
    FPR, is at least the specialist's minus ``floor_tolerance`` (default 0). The smallest such
    value gives up as little cross-institution recall as possible. If the
    global model already meets the floor, lambda = 0 and nothing is blended.

There is no free lunch: at a fixed alert budget, own-typology and cross-
institution recall compete. The floor rule makes that trade-off explicit,
bounded and validated instead of accidental.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score

from .model import LogisticRegressionNP
from .splitnn import SplitNN, WireHook


@dataclass
class PersonalizationConfig:
    finetune_epochs: int = 12
    finetune_lr: float = 2e-3
    prox: float = 1e-2
    neg_per_pos: int = 50
    party_dropout: float = 0.1
    batch_size: int = 256
    lambdas: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0)
    floor_tolerance: float = 0.0
    floor_fpr: float = 0.01


@dataclass
class LocalBook:
    """Everything institution k may train on: shared-train rows plus its local-only rows."""

    Xs: Dict[str, np.ndarray]  # all parties' matrices; absent parties are zero-filled
    present: np.ndarray  # (n, n_parties) bool: which parties really observe each row
    y: np.ndarray  # registry label for shared rows, own-channel label for local-only rows


@dataclass
class ValidationSet:
    """Held-out SHARED customers (all slices visible)."""

    Xs: Dict[str, np.ndarray]
    y_registry: np.ndarray  # fraud of any typology
    y_own: np.ndarray  # fraud confirmed in this institution's own channel


@dataclass
class PersonalizationReport:
    party: str
    finetune_accepted: bool
    finetune_epoch: int
    val_score_global: float
    val_score_finetuned: float
    param_shift: float
    lam: float
    floor_met: bool
    own_recall_val_specialist: float
    own_recall_val_global: float
    own_recall_val_personalized: float
    candidates: List[Tuple[float, float]] = field(default_factory=list)  # (lambda, own recall)


class PersonalizedModel:
    def __init__(self, party: str, model: SplitNN, specialist: LogisticRegressionNP, lam: float) -> None:
        self.party, self.model, self.specialist, self.lam = party, model, specialist, float(lam)

    def logit(self, Xs: Dict[str, np.ndarray]) -> np.ndarray:
        g = self.model.predict_logit(Xs)
        if self.lam == 0.0:
            return g
        return g + self.lam * self.specialist.decision_function(Xs[self.party])


def own_recall_at_fpr(score: np.ndarray, y_registry: np.ndarray, y_own: np.ndarray, fpr: float) -> float:
    """Recall on own-typology fraud at the threshold that flags ``fpr`` of genuinely clean customers."""
    clean = np.asarray(y_registry) == 0
    own = np.asarray(y_own) == 1
    if not own.any() or not clean.any():
        return float("nan")
    thr = np.quantile(np.asarray(score)[clean], 1.0 - fpr)
    return float((np.asarray(score)[own] > thr).mean())


def _val_score(model: SplitNN, val: ValidationSet) -> float:
    """PR-AUC on all fraud + PR-AUC on own-typology fraud vs genuinely clean customers."""
    s = model.predict_logit(val.Xs)
    total = float(average_precision_score(val.y_registry, s))
    keep = (val.y_registry == 0) | (val.y_own == 1)
    own = float(average_precision_score(val.y_own[keep], s[keep])) if (val.y_own == 1).any() else 0.0
    return total + own


def personalize(global_model: SplitNN, party: str, specialist: LogisticRegressionNP,
                book: LocalBook, val: ValidationSet, cfg: Optional[PersonalizationConfig] = None,
                wire: Optional[WireHook] = None, seed: int = 0):
    cfg = cfg or PersonalizationConfig()

    # ---- step 1: proximal local fine-tuning with a no-regret gate ---------------------
    anchor = global_model.state()
    ft = global_model.clone(lr=cfg.finetune_lr, seed=seed)
    val_global = _val_score(ft, val)
    best_score, best_state, best_epoch = val_global, ft.state(), 0
    for epoch in range(1, cfg.finetune_epochs + 1):
        ft.fit(book.Xs, book.y, epochs=1, batch_size=cfg.batch_size, neg_per_pos=cfg.neg_per_pos,
               party_dropout=cfg.party_dropout, present=book.present, trainable={party, "top"},
               prox=cfg.prox, anchor=anchor, wire=wire)
        score = _val_score(ft, val)
        if score > best_score + 1e-9:
            best_score, best_state, best_epoch = score, ft.state(), epoch
    ft.load_state(best_state)
    shift = float(np.linalg.norm(ft.parameter_vector() - global_model.parameter_vector()))

    # ---- step 2: recall-floor blending with the local specialist ----------------------
    g_val = ft.predict_logit(val.Xs)
    s_val = specialist.decision_function(val.Xs[party])
    rec = lambda sc: own_recall_at_fpr(sc, val.y_registry, val.y_own, cfg.floor_fpr)  # noqa: E731
    spec_rec, glob_rec = rec(s_val), rec(g_val)
    candidates = [(lam, rec(g_val + lam * s_val)) for lam in cfg.lambdas]

    if np.isnan(spec_rec):  # no own-typology fraud in validation: nothing to protect
        lam, floor_met, pers_rec = 0.0, True, glob_rec
    else:
        floor = spec_rec - cfg.floor_tolerance
        feasible = [(lam, r) for lam, r in candidates if r >= floor]
        if feasible:
            lam, pers_rec = feasible[0]
            floor_met = True
        else:
            lam, pers_rec = max(candidates, key=lambda c: (c[1], -c[0]))
            floor_met = False

    model = PersonalizedModel(party, ft, specialist, lam)
    report = PersonalizationReport(
        party=party, finetune_accepted=best_epoch > 0, finetune_epoch=best_epoch,
        val_score_global=val_global, val_score_finetuned=best_score, param_shift=shift,
        lam=lam, floor_met=floor_met, own_recall_val_specialist=spec_rec,
        own_recall_val_global=glob_rec, own_recall_val_personalized=pers_rec, candidates=candidates)
    return model, report
