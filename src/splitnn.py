"""Pure-NumPy SplitNN: a non-linear model for VERTICAL federated learning.

Architecture::

    bank_a   features --> [bottom encoder: Linear + ReLU] --\
    bank_b   features --> [bottom encoder: Linear + ReLU] ---+--> concat
    lender_c features --> [bottom encoder: Linear + ReLU] --/       |
                                                                    v
                                     coordinator: Linear + ReLU --> Linear --> logit

Each institution owns its bottom encoder and its optimiser; the coordinator
owns the top MLP and the labels. Per mini-batch the only things that cross the
wire are (up) one embedding matrix per institution and (down) the gradient of
the loss w.r.t. that embedding. Raw features and raw labels never move.

Wide-and-deep: each institution also computes ONE extra scalar, a linear
"skip" score ``x_k . v_k``, which is added straight to the final logit. Single-
institution typologies are close to additive, so this path learns them from few
positives; the deep path adds what additivity cannot express.

The hidden layer in the TOP model is what allows cross-institution
interactions (e.g. "moderately active at bank_a AND bank_b AND lender_c"):
with a linear top the whole model would be additive across institutions.

Rare-event handling: every epoch uses all positives plus a fresh random sample
of negatives (``neg_per_pos``). That shifts predicted probabilities upward, so
scores must be calibrated afterwards (see ``metrics.PlattCalibrator``).

Missing parties: the coordinator learns a default embedding per institution
and, with ``party_dropout``, trains the model to cope when an institution's
view of a customer is absent (customers who exist at only one institution).
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

State = Dict[str, Dict[str, np.ndarray]]
WireHook = Callable[[str, int, np.ndarray], None]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


class Adam:
    """Adam with decoupled weight decay (matrices only) and an optional proximal pull."""

    def __init__(self, lr: float, weight_decay: float = 0.0, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr, self.wd, self.b1, self.b2, self.eps = lr, weight_decay, beta1, beta2, eps
        self.t = 0
        self._m: Dict[str, np.ndarray] = {}
        self._v: Dict[str, np.ndarray] = {}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray],
             anchors: Optional[Dict[str, np.ndarray]] = None, prox: float = 0.0) -> None:
        self.t += 1
        for k, p in params.items():
            g = grads[k]
            if prox > 0.0 and anchors is not None:
                g = g + prox * (p - anchors[k])
            m = self._m.get(k, np.zeros_like(p))
            v = self._v.get(k, np.zeros_like(p))
            m = self.b1 * m + (1 - self.b1) * g
            v = self.b2 * v + (1 - self.b2) * g * g
            self._m[k], self._v[k] = m, v
            mhat = m / (1 - self.b1 ** self.t)
            vhat = v / (1 - self.b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)
            if self.wd and k.startswith("W"):
                p -= self.lr * self.wd * p


class BottomEncoder:
    """An institution's private encoder: Linear + ReLU embedding, plus a linear skip score."""

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator, wide: bool = True) -> None:
        self.params = {
            "W": rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, out_dim)),
            "b": np.zeros(out_dim),
        }
        self.wide = wide
        if wide:
            self.params["V"] = np.zeros(in_dim)
        self._x: Optional[np.ndarray] = None
        self._z: Optional[np.ndarray] = None

    def forward(self, X: np.ndarray):
        """Returns (embedding, skip_score); both are what this institution sends upward."""
        z = X @ self.params["W"] + self.params["b"]
        self._x, self._z = X, z
        skip = X @ self.params["V"] if self.wide else np.zeros(len(X))
        return np.maximum(z, 0.0), skip

    def backward(self, grad_h: np.ndarray, grad_skip: np.ndarray) -> Dict[str, np.ndarray]:
        dz = grad_h * (self._z > 0)
        grads = {"W": self._x.T @ dz, "b": dz.sum(axis=0)}
        if self.wide:
            grads["V"] = self._x.T @ grad_skip
        return grads


class TopModel:
    """Coordinator's MLP over the concatenated embeddings (plus default embeddings)."""

    def __init__(self, n_parties: int, embed_dim: int, hidden: int, rng: np.random.Generator) -> None:
        d = n_parties * embed_dim
        self.n_parties, self.embed_dim = n_parties, embed_dim
        self.params = {
            "mu": np.zeros((n_parties, embed_dim)),
            "W1": rng.normal(0.0, np.sqrt(2.0 / d), size=(d, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0.0, np.sqrt(1.0 / hidden), size=hidden),
            "b2": np.zeros(1),
        }
        self._c: Optional[tuple] = None

    def forward(self, embs: np.ndarray, present: np.ndarray) -> np.ndarray:
        p = self.params
        eff = np.where(present[:, :, None], embs, p["mu"][None, :, :])
        cat = eff.reshape(len(embs), -1)
        z1 = cat @ p["W1"] + p["b1"]
        h = np.maximum(z1, 0.0)
        self._c = (cat, z1, h, present)
        return h @ p["W2"] + p["b2"][0]

    def backward(self, dlogit: np.ndarray):
        cat, z1, h, present = self._c
        p = self.params
        dz1 = (dlogit[:, None] * p["W2"][None, :]) * (z1 > 0)
        dcat = (dz1 @ p["W1"].T).reshape(len(cat), self.n_parties, self.embed_dim)
        grads = {
            "W1": cat.T @ dz1,
            "b1": dz1.sum(axis=0),
            "W2": h.T @ dlogit,
            "b2": np.array([dlogit.sum()]),
            "mu": (dcat * (~present)[:, :, None]).sum(axis=0),
        }
        return grads, dcat * present[:, :, None]


class SplitNN:
    """Vertical-FL model: private bottoms at each institution, a shared top at the coordinator."""

    def __init__(self, party_dims: Mapping[str, int], embed_dim: int = 8, top_hidden: int = 16,
                 lr: float = 3e-3, weight_decay: float = 1e-4, seed: int = 0,
                 wide: bool = True) -> None:
        self.wide = bool(wide)
        self.party_dims = dict(party_dims)
        self.parties: List[str] = list(self.party_dims)
        self.embed_dim, self.top_hidden = int(embed_dim), int(top_hidden)
        self.lr, self.weight_decay, self.seed = float(lr), float(weight_decay), int(seed)
        rng = np.random.default_rng(seed)
        self.bottoms = {p: BottomEncoder(d, self.embed_dim, rng, self.wide) for p, d in self.party_dims.items()}
        self.top = TopModel(len(self.parties), self.embed_dim, self.top_hidden, rng)
        self._opt = {p: Adam(self.lr, self.weight_decay) for p in self.parties}
        self._opt["top"] = Adam(self.lr, self.weight_decay)
        self._rng = np.random.default_rng([seed, 1])

    # ------------------------------------------------------------------ state
    def _params_of(self, name: str) -> Dict[str, np.ndarray]:
        return self.top.params if name == "top" else self.bottoms[name].params

    def state(self) -> State:
        return {n: {k: v.copy() for k, v in self._params_of(n).items()} for n in [*self.parties, "top"]}

    def load_state(self, state: State) -> None:
        for n in [*self.parties, "top"]:
            for k, v in state[n].items():
                self._params_of(n)[k][...] = v

    def clone(self, lr: Optional[float] = None, seed: Optional[int] = None) -> "SplitNN":
        new = SplitNN(self.party_dims, self.embed_dim, self.top_hidden,
                      self.lr if lr is None else lr, self.weight_decay,
                      self.seed + 1 if seed is None else seed, self.wide)
        new.load_state(self.state())
        return new

    def parameter_vector(self, names: Optional[Iterable[str]] = None) -> np.ndarray:
        names = list(names) if names is not None else [*self.parties, "top"]
        return np.concatenate([self._params_of(n)[k].ravel() for n in names
                               for k in sorted(self._params_of(n))])

    # -------------------------------------------------------------- inference
    def predict_logit(self, Xs: Mapping[str, Optional[np.ndarray]],
                      present: Optional[np.ndarray] = None, batch_size: int = 20000) -> np.ndarray:
        """Logit per row. A party whose matrix is ``None`` is treated as absent."""
        n = next(len(v) for v in Xs.values() if v is not None)
        P, E = len(self.parties), self.embed_dim
        if present is None:
            present = np.ones((n, P), dtype=bool)
        present = present.copy()
        for j, p in enumerate(self.parties):
            if Xs.get(p) is None:
                present[:, j] = False
        out = np.empty(n)
        for s in range(0, n, batch_size):
            sl = slice(s, s + batch_size)
            pres = present[sl]
            embs = np.zeros((len(pres), P, E))
            skip = np.zeros(len(pres))
            for j, p in enumerate(self.parties):
                if Xs.get(p) is not None:
                    h, sc = self.bottoms[p].forward(Xs[p][sl])
                    embs[:, j, :] = h
                    skip += sc * pres[:, j]
            out[sl] = self.top.forward(embs, pres) + skip
        return out

    def predict_proba(self, Xs, present=None) -> np.ndarray:
        return sigmoid(self.predict_logit(Xs, present))

    # --------------------------------------------------------------- training
    def loss_and_grads(self, Xb: Mapping[str, np.ndarray], yb: np.ndarray, present: np.ndarray,
                       wire: Optional[WireHook] = None, step: int = 0):
        """One forward/backward pass of the VFL protocol (no parameter update)."""
        b, P, E = len(yb), len(self.parties), self.embed_dim
        embs = np.zeros((b, P, E))
        skips = np.zeros((b, P))
        for j, p in enumerate(self.parties):
            h, sc = self.bottoms[p].forward(Xb[p])  # computed at the institution
            embs[:, j, :], skips[:, j] = h, sc
            if wire is not None:
                wire(p, step, np.hstack([h, sc[:, None]]))  # the message the coordinator receives
        logit = self.top.forward(embs, present) + (skips * present).sum(axis=1)  # at the coordinator
        loss = float(np.mean(np.logaddexp(0.0, logit) - yb * logit))
        dlogit = (sigmoid(logit) - yb) / b
        grads_top, dembs = self.top.backward(dlogit)
        grads = {"top": grads_top}
        for j, p in enumerate(self.parties):  # gradient message sent back down to each institution
            grads[p] = self.bottoms[p].backward(dembs[:, j, :], dlogit * present[:, j])
        return loss, grads

    def fit(self, Xs: Mapping[str, np.ndarray], y: np.ndarray, epochs: int = 1,
            batch_size: int = 256, neg_per_pos: Optional[int] = 20, party_dropout: float = 0.0,
            present: Optional[np.ndarray] = None, trainable: Optional[Iterable[str]] = None,
            prox: float = 0.0, anchor: Optional[State] = None,
            wire: Optional[WireHook] = None) -> List[float]:
        """Train for ``epochs``; returns the mean loss of each epoch."""
        y = np.asarray(y, dtype=float)
        P = len(self.parties)
        trainable = set(trainable) if trainable is not None else {*self.parties, "top"}
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if len(pos) == 0:
            raise ValueError("training data contains no positive examples")
        history: List[float] = []
        step = 0
        for _ in range(int(epochs)):
            k = len(neg) if neg_per_pos is None else min(len(neg), int(neg_per_pos) * len(pos))
            idx_all = np.concatenate([pos, self._rng.choice(neg, size=k, replace=False)])
            self._rng.shuffle(idx_all)
            losses = []
            for s in range(0, len(idx_all), batch_size):
                idx = idx_all[s : s + batch_size]
                pres = np.ones((len(idx), P), bool) if present is None else present[idx].copy()
                if party_dropout > 0.0:
                    drop = self._rng.random((len(idx), P)) < party_dropout
                    kept = pres & ~drop
                    pres = np.where(kept.any(axis=1, keepdims=True), kept, pres)
                loss, grads = self.loss_and_grads({p: Xs[p][idx] for p in self.parties},
                                                  y[idx], pres, wire, step)
                for name in [*self.parties, "top"]:
                    if name in trainable:
                        self._opt[name].step(self._params_of(name), grads[name],
                                             anchor[name] if anchor is not None else None, prox)
                losses.append(loss)
                step += 1
            history.append(float(np.mean(losses)))
        return history


def fit_early_stopping(model: SplitNN, Xtr: Mapping[str, np.ndarray], ytr: np.ndarray,
                       Xva: Mapping[str, np.ndarray], yva: np.ndarray, max_epochs: int = 100,
                       patience: int = 24, eval_every: int = 3, wire: Optional[WireHook] = None,
                       **fit_kwargs) -> Dict[str, object]:
    """Train epoch by epoch, keep the parameters with the best validation PR-AUC."""
    from sklearn.metrics import average_precision_score

    best_ap, best_state, best_epoch = -1.0, model.state(), 0
    curve: List[float] = []
    for epoch in range(1, int(max_epochs) + 1):
        model.fit(Xtr, ytr, epochs=1, wire=wire, **fit_kwargs)
        if epoch % eval_every == 0:
            ap = float(average_precision_score(yva, model.predict_logit(Xva)))
            curve.append(ap)
            if ap > best_ap:
                best_ap, best_state, best_epoch = ap, model.state(), epoch
            elif epoch - best_epoch >= patience:
                break
    model.load_state(best_state)
    return {"best_val_pr_auc": best_ap, "best_epoch": best_epoch, "epochs_run": epoch, "val_curve": curve}
