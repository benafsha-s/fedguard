"""DPDP Zero-Leakage wire auditor for FedGuard v2.

In v2 the coordinator never receives weight vectors (that was v1 / FedAvg).
What crosses an institution boundary is:

  * PSI tokens        - opaque 128-bit keyed hashes (never PAN / customer_id)
  * registry feed     - tokens of customers confirmed as fraud, same format
  * embedding batches - one row per customer in the mini-batch, ``wire_dim``
                        floats (embedding + linear skip score)

Every inbound message is audited before the coordinator touches it:

  PSI / registry : every item must be a lowercase 32-hex token, no duplicates,
                   sender registered, size bounded; anything else is scanned for
                   PII (PAN, masked PAN, customer id, e-mail, phone, Aadhaar).
  embedding      : strict schema {kind, party, step, embedding}; embedding must
                   be a finite float matrix of the agreed width, at most
                   ``max_rows`` rows, bounded magnitude; no extra fields.

The auditor is a guardrail, not a proof of privacy: embeddings can still leak
information (see README). It does guarantee that no identifier, record or
free-form field travels over the wire.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .psi import TOKEN_RE
from .server import FORBIDDEN_KEYS, PII_PATTERNS
from .vfl_data import PARTIES

EMBEDDING_KEYS = frozenset({"kind", "party", "step", "embedding"})


class WireViolation(RuntimeError):
    """Raised by the training hook when a message fails the audit."""


@dataclass
class WireReport:
    kind: str
    party: Optional[str]
    passed: bool
    payload_bytes: int
    pii_leaked: int
    violations: List[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "PASS" if self.passed else "FAIL"


@dataclass
class WireStats:
    messages: int = 0
    passed: int = 0
    failed: int = 0
    total_bytes: int = 0
    max_bytes: int = 0
    pii_leaked: int = 0
    first_violations: List[str] = field(default_factory=list)


def _count_pii(text: str) -> int:
    return sum(len(p.findall(text)) for p in PII_PATTERNS.values())


class VFLWireAuditor:
    def __init__(self, wire_dim: int, max_rows: int = 4096, max_abs: float = 1e4,
                 allowed_parties: Sequence[str] = PARTIES, max_tokens: int = 2_000_000) -> None:
        self.wire_dim = int(wire_dim)
        self.max_rows = int(max_rows)
        self.max_abs = float(max_abs)
        self.allowed_parties = frozenset(allowed_parties)
        self.max_tokens = int(max_tokens)
        self.stats: Dict[str, WireStats] = {}

    # ----------------------------------------------------------------- helpers
    def _record(self, rep: WireReport) -> WireReport:
        st = self.stats.setdefault(rep.kind, WireStats())
        st.messages += 1
        st.passed += int(rep.passed)
        st.failed += int(not rep.passed)
        st.total_bytes += rep.payload_bytes
        st.max_bytes = max(st.max_bytes, rep.payload_bytes)
        st.pii_leaked += rep.pii_leaked
        if not rep.passed and len(st.first_violations) < 5:
            st.first_violations.append(f"{rep.party}: {rep.violations[0]}")
        return rep

    # --------------------------------------------------------------------- PSI
    def audit_psi_message(self, party: str, tokens: Sequence[Any], kind: str = "psi") -> WireReport:
        violations: List[str] = []
        pii = 0
        if party not in self.allowed_parties:
            violations.append(f"sender {party!r} is not a registered participant")
        if not isinstance(tokens, (list, tuple)):
            violations.append("tokens must be a list")
            return self._record(WireReport(kind, party, False, 0, 0, violations))
        if len(tokens) > self.max_tokens:
            violations.append(f"too many tokens: {len(tokens)} > {self.max_tokens}")
        nbytes = 0
        bad = 0
        for t in tokens:
            if isinstance(t, str) and TOKEN_RE.match(t):
                nbytes += len(t)
                continue
            bad += 1
            if isinstance(t, str):
                nbytes += len(t.encode("utf-8"))
                pii += _count_pii(t)
        if bad:
            violations.append(f"{bad} item(s) are not 128-bit hex tokens (raw identifiers?)")
        if pii:
            violations.append(f"PII markers detected: {pii}")
        if not bad and len(set(tokens)) != len(tokens):
            violations.append("duplicate tokens")
        return self._record(WireReport(kind, party, not violations, nbytes, pii, violations))

    # --------------------------------------------------------------- embeddings
    def audit_embedding_message(self, msg: Mapping[str, Any]) -> WireReport:
        violations: List[str] = []
        pii = 0
        party = msg.get("party") if isinstance(msg, Mapping) else None
        if not isinstance(msg, Mapping):
            return self._record(WireReport("embedding", None, False, 0, 0, ["message must be a mapping"]))

        for key, val in msg.items():
            if isinstance(key, str) and key.strip().lower() in FORBIDDEN_KEYS:
                pii += 1
            if isinstance(val, str):
                pii += _count_pii(val)
        extra, missing = set(msg) - EMBEDDING_KEYS, EMBEDDING_KEYS - set(msg)
        if extra:
            violations.append(f"unexpected fields (embeddings only): {sorted(map(str, extra))}")
        if missing:
            violations.append(f"missing fields: {sorted(missing)}")
        if msg.get("kind") != "embedding":
            violations.append("kind must be 'embedding'")
        if party not in self.allowed_parties:
            violations.append(f"sender {party!r} is not a registered participant")
        step = msg.get("step")
        if not isinstance(step, (int, np.integer)) or isinstance(step, bool) or step < 0:
            violations.append("step must be a non-negative integer")

        emb = msg.get("embedding")
        nbytes = 0
        if not isinstance(emb, np.ndarray) or emb.ndim != 2 or not np.issubdtype(emb.dtype, np.floating):
            violations.append("embedding must be a 2-D float array")
        else:
            nbytes = int(emb.nbytes)
            if emb.shape[1] != self.wire_dim:
                violations.append(f"embedding width {emb.shape[1]} != agreed {self.wire_dim}")
            if emb.shape[0] > self.max_rows:
                violations.append(f"batch too large: {emb.shape[0]} rows > {self.max_rows}")
            if not np.isfinite(emb).all():
                violations.append("embedding contains NaN/Inf")
            elif emb.size and float(np.abs(emb).max()) > self.max_abs:
                violations.append("embedding magnitude out of bounds")
        if pii:
            violations.append(f"PII markers detected: {pii}")
        return self._record(WireReport("embedding", party if isinstance(party, str) else None,
                                       not violations, nbytes, pii, violations))

    def embedding_hook(self) -> Callable[[str, int, np.ndarray], None]:
        """Hook for ``SplitNN.fit(wire=...)``: audits each upward embedding message."""
        def _hook(party: str, step: int, array: np.ndarray) -> None:
            rep = self.audit_embedding_message(
                {"kind": "embedding", "party": party, "step": step, "embedding": array})
            if not rep.passed:
                raise WireViolation(f"{party}: {rep.violations[0]}")
        return _hook

    # ------------------------------------------------------------------ summary
    def total(self) -> WireStats:
        tot = WireStats()
        for st in self.stats.values():
            tot.messages += st.messages
            tot.passed += st.passed
            tot.failed += st.failed
            tot.total_bytes += st.total_bytes
            tot.max_bytes = max(tot.max_bytes, st.max_bytes)
            tot.pii_leaked += st.pii_leaked
        return tot
