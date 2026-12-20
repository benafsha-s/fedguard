"""Central server: DPDP Zero-Leakage Auditor + sample-weighted FedAvg aggregator.

Every payload arrives as raw JSON text/bytes. Before it can influence the global
model it must pass the auditor:

  1. well-formed JSON, no duplicate keys, top level is an object
  2. STRICT schema: exactly {node_id, num_samples, weights, bias}
  3. payload byte size <= limit
  4. correct types / ranges; ``weights`` is a flat list of finite numbers whose
     length matches the model dimension; node is registered
  5. no PII markers (forbidden field names, PAN / masked-PAN / customer-id /
     e-mail / phone / Aadhaar patterns) anywhere in the structure, and no
     nested records smuggled inside ``weights``

Only payloads that PASS are aggregated:

    w_global = sum_k (n_k / N) * w_k        b_global = sum_k (n_k / N) * b_k
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .model import LogisticRegressionNP

ALLOWED_KEYS = frozenset({"node_id", "num_samples", "weights", "bias"})

# Field names that must never appear in a payload (normalised: lower-case).
FORBIDDEN_KEYS = frozenset(
    {
        "customer_id", "customerid", "pan", "pan_masked", "pan_number", "aadhaar",
        "aadhar", "name", "full_name", "email", "phone", "mobile", "address", "dob",
        "account_number", "account_no", "ifsc", "records", "rows", "data", "samples",
        "features", "x", "y", "label", "labels", "is_risky", "risk_pattern",
    }
)

PII_PATTERNS: Dict[str, "re.Pattern[str]"] = {
    "pan": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "pan_masked": re.compile(r"\b[A-Z]{5}\*{4}[A-Z]\b"),
    "customer_id": re.compile(r"\bCUST-[A-Z]?[0-9]{4,}\b"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"(?<![0-9])(?:\+91[\s-]?)?[6-9][0-9]{9}(?![0-9])"),
    "aadhaar": re.compile(r"(?<![0-9])[0-9]{4}\s?[0-9]{4}\s?[0-9]{4}(?![0-9])"),
}

_NODE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}$")

Number = (int, float)


def _is_number(x: Any) -> bool:
    return isinstance(x, Number) and not isinstance(x, bool)


# --------------------------------------------------------------------------- #
# DPDP Zero-Leakage Auditor
# --------------------------------------------------------------------------- #
@dataclass
class AuditReport:
    node_id: Optional[str]
    passed: bool
    payload_bytes: int
    pii_leaked: int
    violations: List[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "PASS" if self.passed else "FAIL"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "status": self.status,
            "payload_bytes": self.payload_bytes,
            "pii_leaked": self.pii_leaked,
            "violations": list(self.violations),
        }


class DPDPAuditor:
    """Inspects every incoming weight payload; rejects anything beyond weights."""

    def __init__(
        self,
        expected_dim: Optional[int] = None,
        max_payload_bytes: int = 4096,
        allowed_nodes: Optional[Iterable[str]] = None,
        max_num_samples: int = 10_000_000,
        max_abs_value: float = 1e6,
        max_dim: int = 4096,
    ) -> None:
        self.expected_dim = expected_dim
        self.max_payload_bytes = int(max_payload_bytes)
        self.allowed_nodes: Optional[Set[str]] = set(allowed_nodes) if allowed_nodes else None
        self.max_num_samples = int(max_num_samples)
        self.max_abs_value = float(max_abs_value)
        self.max_dim = int(max_dim)

    # ----------------------------------------------------------------- public
    def audit(self, raw: Union[str, bytes, Dict[str, Any]]) -> AuditReport:
        violations: List[str] = []

        # -- serialise to bytes so the size check reflects what is on the wire
        if isinstance(raw, dict):
            try:
                raw_bytes = json.dumps(raw, separators=(",", ":")).encode("utf-8")
            except (TypeError, ValueError) as exc:
                return AuditReport(None, False, 0, 0, [f"payload is not JSON-serialisable: {exc}"])
        elif isinstance(raw, str):
            raw_bytes = raw.encode("utf-8")
        elif isinstance(raw, (bytes, bytearray)):
            raw_bytes = bytes(raw)
        else:
            return AuditReport(None, False, 0, 0, [f"unsupported payload type {type(raw).__name__}"])

        size = len(raw_bytes)
        if size > self.max_payload_bytes:
            violations.append(f"payload too large: {size} B > limit {self.max_payload_bytes} B")

        # -- parse
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            violations.append("payload is not valid UTF-8")
            return AuditReport(None, False, size, 0, violations)

        duplicates: List[str] = []

        def _hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
            seen: Set[str] = set()
            for key, _ in pairs:
                if key in seen:
                    duplicates.append(key)
                seen.add(key)
            return dict(pairs)

        try:
            obj = json.loads(text, object_pairs_hook=_hook)
        except (ValueError, RecursionError):
            violations.append("malformed JSON")
            pii = self._count_pii_in_text(text)
            if pii:
                violations.append(f"PII markers detected: {pii}")
            return AuditReport(None, False, size, pii, violations)

        if duplicates:
            violations.append(f"duplicate JSON keys: {sorted(set(duplicates))}")

        # -- PII scan over the whole structure (even if the schema is wrong)
        pii = self._count_pii(obj)
        if pii:
            violations.append(f"PII markers detected: {pii}")

        if not isinstance(obj, dict):
            violations.append("top-level JSON value must be an object")
            return AuditReport(None, False, size, pii, violations)

        node_id = obj.get("node_id") if isinstance(obj.get("node_id"), str) else None

        # -- strict schema
        keys = set(obj.keys())
        extra, missing = keys - ALLOWED_KEYS, ALLOWED_KEYS - keys
        if extra:
            violations.append(f"unexpected fields (only weights allowed): {sorted(extra)}")
        if missing:
            violations.append(f"missing required fields: {sorted(missing)}")

        # -- field-level checks
        if "node_id" in obj:
            self._check_node_id(obj["node_id"], violations)
        if "num_samples" in obj:
            self._check_num_samples(obj["num_samples"], violations)
        if "weights" in obj:
            self._check_weights(obj["weights"], violations)
        if "bias" in obj:
            self._check_bias(obj["bias"], violations)

        return AuditReport(node_id, not violations, size, pii, violations)

    # ----------------------------------------------------------- field checks
    def _check_node_id(self, value: Any, violations: List[str]) -> None:
        if not isinstance(value, str) or not _NODE_ID_RE.match(value):
            violations.append("node_id must be a short lowercase identifier")
        elif self.allowed_nodes is not None and value not in self.allowed_nodes:
            violations.append(f"node_id {value!r} is not a registered participant")

    def _check_num_samples(self, value: Any, violations: List[str]) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            violations.append("num_samples must be an integer")
        elif not 1 <= value <= self.max_num_samples:
            violations.append(f"num_samples out of range [1, {self.max_num_samples}]")

    def _check_weights(self, value: Any, violations: List[str]) -> None:
        if not isinstance(value, list):
            violations.append("weights must be a flat list of numbers")
            return
        if not all(_is_number(x) for x in value):
            violations.append(
                "weights must contain only numbers (nested/non-numeric entries look like raw records)"
            )
            return
        if len(value) > self.max_dim:
            violations.append(f"weights too long: {len(value)} > {self.max_dim}")
        if self.expected_dim is not None and len(value) != self.expected_dim:
            violations.append(f"weights length {len(value)} != model dimension {self.expected_dim}")
        if any(not math.isfinite(x) for x in value):
            violations.append("weights contain NaN/Inf")
        elif any(abs(x) > self.max_abs_value for x in value):
            violations.append("weights contain implausibly large values")

    def _check_bias(self, value: Any, violations: List[str]) -> None:
        if not _is_number(value):
            violations.append("bias must be a number")
        elif not math.isfinite(value) or abs(value) > self.max_abs_value:
            violations.append("bias is NaN/Inf or implausibly large")

    # -------------------------------------------------------------- PII scan
    @staticmethod
    def _count_in_string(text: str) -> int:
        return sum(len(p.findall(text)) for p in PII_PATTERNS.values())

    def _count_pii_in_text(self, text: str) -> int:
        return self._count_in_string(text)

    def _count_pii(self, obj: Any) -> int:
        """Iteratively walk every key and string value; count PII markers."""
        hits = 0
        stack: List[Any] = [obj]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                for key, val in cur.items():
                    if key.strip().lower() in FORBIDDEN_KEYS:
                        hits += 1
                    hits += self._count_in_string(key)
                    stack.append(val)
            elif isinstance(cur, list):
                stack.extend(cur)
            elif isinstance(cur, str):
                hits += self._count_in_string(cur)
        return hits


# --------------------------------------------------------------------------- #
# Federated Averaging
# --------------------------------------------------------------------------- #
Update = Tuple[np.ndarray, float, int]  # (weights, bias, num_samples)


def federated_average(updates: Sequence[Update]) -> Tuple[np.ndarray, float]:
    """Sample-weighted FedAvg:  w = sum_k (n_k / N) w_k,  b = sum_k (n_k / N) b_k."""
    if len(updates) == 0:
        raise ValueError("FedAvg needs at least one update")
    counts = np.array([n for _, _, n in updates], dtype=float)
    if np.any(counts <= 0):
        raise ValueError("every num_samples must be positive")
    dim = np.asarray(updates[0][0]).shape
    if len(dim) != 1:
        raise ValueError("weights must be 1-D vectors")
    W = np.stack([np.asarray(w, dtype=float) for w, _, _ in updates])
    if W.shape[1:] != dim:
        raise ValueError("all weight vectors must share the same dimension")
    biases = np.array([b for _, b, _ in updates], dtype=float)
    coeff = counts / counts.sum()
    return coeff @ W, float(coeff @ biases)


class FedAvgServer:
    """Audits every payload, then aggregates the accepted ones with FedAvg."""

    def __init__(
        self,
        n_features: int,
        registered_nodes: Iterable[str],
        auditor: Optional[DPDPAuditor] = None,
    ) -> None:
        self.n_features = int(n_features)
        self.registered_nodes = tuple(registered_nodes)
        self.auditor = auditor or DPDPAuditor(
            expected_dim=self.n_features, allowed_nodes=self.registered_nodes
        )
        self.global_w = np.zeros(self.n_features, dtype=float)
        self.global_b = 0.0
        self.round = 0
        self.audit_log: List[Tuple[int, AuditReport]] = []
        self._accepted: Dict[str, Update] = {}

    # ------------------------------------------------------------------ state
    def global_params(self) -> Tuple[np.ndarray, float]:
        return self.global_w.copy(), float(self.global_b)

    def global_model(self) -> LogisticRegressionNP:
        model = LogisticRegressionNP(self.n_features)
        return model.set_params(self.global_w, self.global_b)

    @property
    def num_accepted(self) -> int:
        return len(self._accepted)

    # ---------------------------------------------------------------- receive
    def receive(self, raw: Union[str, bytes, Dict[str, Any]]) -> AuditReport:
        """Audit one payload; accept it for aggregation only if it passes."""
        report = self.auditor.audit(raw)
        if report.passed:
            payload = json.loads(raw if not isinstance(raw, dict) else json.dumps(raw))
            node_id = payload["node_id"]
            if node_id in self._accepted:
                report.passed = False
                report.violations.append(f"duplicate submission from {node_id!r} this round")
            else:
                self._accepted[node_id] = (
                    np.asarray(payload["weights"], dtype=float),
                    float(payload["bias"]),
                    int(payload["num_samples"]),
                )
        self.audit_log.append((self.round + 1, report))
        return report

    # -------------------------------------------------------------- aggregate
    def aggregate(self) -> Tuple[np.ndarray, float]:
        """FedAvg over the payloads accepted this round, then start a new round."""
        w, b = federated_average(list(self._accepted.values()))
        self.global_w, self.global_b = w, b
        self._accepted = {}
        self.round += 1
        return self.global_params()

    def run_round(self, raw_payloads: Iterable[Union[str, bytes, Dict[str, Any]]]) -> List[AuditReport]:
        """Audit all payloads of a round and aggregate the ones that pass."""
        reports = [self.receive(p) for p in raw_payloads]
        self.aggregate()
        return reports
