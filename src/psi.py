"""Lightweight hash-based Private Set Intersection (PSI) for customer alignment.

Goal: let bank_a, bank_b and lender_c discover WHICH customers they have in
common (so their feature slices can be lined up row-for-row) without ever
sending a raw ID, PAN or customer_id to anyone.

Protocol (keyed-hash PSI with an untrusted matcher):

  1. The institutions agree on a secret ``master_key`` out of band. The
     coordinator never receives it.
  2. For each PSI session a fresh ``session_key = HMAC(master_key, session_id)``
     is derived, so tokens from two sessions cannot be linked.
  3. Each institution sends the coordinator only
         token = HMAC-SHA256(session_key, canonical_pan)[:16 bytes].hex()
  4. The coordinator intersects the token sets and returns the sorted list of
     tokens present at EVERY institution. Each institution maps those tokens
     back to its own rows, which gives all parties the same row order.

What the coordinator learns: set sizes and the (opaque) intersection tokens.
It cannot brute-force the PAN space because it lacks the key - a plain
unkeyed SHA-256 of a PAN could be dictionary-attacked, which the test-suite
demonstrates.

Security model (honest-but-curious coordinator). This is a lightweight
construction: if the coordinator colluded with ANY institution (who knows the
key) the PAN space could be enumerated. Production deployments should use an
OPRF / ECDH-based PSI; the interfaces here are shaped so that swap is local.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

TOKEN_BYTES = 16
TOKEN_RE = re.compile(r"^[0-9a-f]{%d}$" % (TOKEN_BYTES * 2))


def canonicalize_id(raw: str) -> str:
    """Normalise an identifier so formatting differences do not break matching."""
    return str(raw).strip().upper()


def new_master_key(seed: Optional[int] = None) -> bytes:
    """Fresh 256-bit key. A seed makes simulations reproducible (never do this in production)."""
    if seed is None:
        return os.urandom(32)
    return hashlib.sha256(("fedguard-psi-master-%d" % seed).encode("ascii")).digest()


def derive_session_key(master_key: bytes, session_id: str) -> bytes:
    return hmac.new(master_key, b"session|" + session_id.encode("utf-8"), hashlib.sha256).digest()


def tokenize(ids: Iterable[str], session_key: bytes) -> List[str]:
    return [
        hmac.digest(session_key, canonicalize_id(x).encode("utf-8"), "sha256")[:TOKEN_BYTES].hex()
        for x in ids
    ]


class PSIParty:
    """One institution's side of the protocol. Raw IDs never leave this object."""

    def __init__(self, name: str, ids: Sequence[str], master_key: bytes) -> None:
        self.name = name
        self._ids = list(ids)
        self._master_key = master_key
        self._token_to_row: Dict[str, int] = {}
        self._session: Optional[str] = None

    def blinded_set(self, session_id: str) -> List[str]:
        """The ONLY message this party sends during PSI: opaque tokens."""
        tokens = tokenize(self._ids, derive_session_key(self._master_key, session_id))
        if len(set(tokens)) != len(tokens):
            raise ValueError(f"{self.name}: duplicate identifiers in the local set")
        self._token_to_row = {t: i for i, t in enumerate(tokens)}
        self._session = session_id
        return tokens

    def align(self, intersection_tokens: Sequence[str]) -> np.ndarray:
        """Local row indices, ordered exactly like the coordinator's intersection list."""
        if self._session is None:
            raise RuntimeError("call blinded_set() before align()")
        try:
            return np.array([self._token_to_row[t] for t in intersection_tokens], dtype=int)
        except KeyError as exc:
            raise ValueError("coordinator returned a token this party never sent") from exc

    def tokens_for_rows(self, rows: Iterable[int]) -> List[str]:
        """Tokens of selected local rows (e.g. customers confirmed as fraud in the registry)."""
        inv = {i: t for t, i in self._token_to_row.items()}
        return [inv[int(r)] for r in rows]


@dataclass
class PSIResult:
    session_id: str
    intersection_tokens: List[str]
    indices: Dict[str, np.ndarray]  # party -> local row index per intersection token
    set_sizes: Dict[str, int]
    transcript: Dict[str, List[str]] = field(repr=False, default_factory=dict)  # what the coordinator saw

    @property
    def size(self) -> int:
        return len(self.intersection_tokens)


class PSICoordinator:
    """Untrusted matcher. Sees only opaque tokens, never IDs and never the key."""

    def __init__(self, auditor=None) -> None:
        self.auditor = auditor
        self.received: Dict[str, List[str]] = {}

    def receive(self, party: str, tokens: Sequence[str]) -> None:
        if self.auditor is not None:
            report = self.auditor.audit_psi_message(party, tokens)
            if not report.passed:
                raise ValueError(f"PSI message from {party} rejected: {report.violations[:2]}")
        self.received[party] = list(tokens)

    def intersect(self) -> List[str]:
        if not self.received:
            raise ValueError("no PSI messages received")
        common = set.intersection(*(set(t) for t in self.received.values()))
        return sorted(common)


def run_psi(
    parties: Sequence[PSIParty], session_id: str, coordinator: Optional[PSICoordinator] = None
) -> PSIResult:
    """Run one full PSI session across all parties and return the aligned row indices."""
    coord = coordinator or PSICoordinator()
    coord.received = {}
    for p in parties:
        coord.receive(p.name, p.blinded_set(session_id))
    common = coord.intersect()
    indices = {p.name: p.align(common) for p in parties}
    return PSIResult(
        session_id=session_id,
        intersection_tokens=common,
        indices=indices,
        set_sizes={k: len(v) for k, v in coord.received.items()},
        transcript={k: list(v) for k, v in coord.received.items()},
    )
