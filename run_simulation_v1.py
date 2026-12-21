"""FedGuard end-to-end simulation: Siloed vs. Federated (FedAvg) + DPDP audit.

Usage (Windows PowerShell):   py run_simulation_v1.py
Usage (macOS / Linux):        python3 run_simulation_v1.py

Optional flags:  --rounds 30 --local-epochs 1 --seed 42 --dp-noise 0.05 --verbose-audit
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data_gen import (
    FEATURE_COLUMNS,
    GLOBAL_TEST_ID,
    N_FEATURES,
    NODE_IDS,
    NODE_PATTERN,
    PATTERN_COLUMN,
    PII_COLUMNS,
    RISK_PATTERNS,
    generate_all,
    load_dataset,
    pii_values,
    split_xy,
)
from src.model import LogisticRegressionNP, evaluate_model
from src.node import DPConfig, LocalNode
from src.server import AuditReport, FedAvgServer


# --------------------------------------------------------------------------- #
# Config / result containers
# --------------------------------------------------------------------------- #
@dataclass
class SimulationConfig:
    seed: int = 42
    rounds: int = 30
    local_epochs: int = 1
    n_per_node: int = 2500
    n_test: int = 4000
    threshold: float = 0.5
    dp_noise: float = 0.0  # noise_multiplier; 0 disables differential privacy
    dp_clip: float = 2.0
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    verbose: bool = True
    verbose_audit: bool = False


@dataclass
class SimulationResult:
    config: SimulationConfig
    dataset_summary: Dict[str, Dict[str, object]] = field(default_factory=dict)
    siloed: Dict[str, Dict[str, float]] = field(default_factory=dict)
    federated: Dict[str, float] = field(default_factory=dict)
    pattern_recall: Dict[str, Dict[str, float]] = field(default_factory=dict)
    auc_history: List[float] = field(default_factory=list)
    audit_reports: List[Tuple[int, AuditReport]] = field(default_factory=list)
    negative_controls: List[Tuple[str, AuditReport]] = field(default_factory=list)
    tampered_accepted: int = 0
    pii_scan: Dict[str, int] = field(default_factory=dict)
    payload_files: List[Path] = field(default_factory=list)

    @property
    def best_siloed_auc(self) -> float:
        return max(m["roc_auc"] for m in self.siloed.values())

    @property
    def total_pii_leaked(self) -> int:
        return sum(r.pii_leaked for _, r in self.audit_reports)

    @property
    def audit_passed(self) -> bool:
        return (
            all(r.passed for _, r in self.audit_reports)
            and self.total_pii_leaked == 0
            and self.pii_scan.get("leaks", 1) == 0
            and self.tampered_accepted == 0
        )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _say(cfg: SimulationConfig, text: str = "") -> None:
    if cfg.verbose:
        print(text)


def _pattern_recall(model: LogisticRegressionNP, X: np.ndarray, patterns: np.ndarray, thr: float) -> Dict[str, float]:
    pred = model.predict(X, thr)
    return {p: float(pred[patterns == p].mean()) for p in RISK_PATTERNS}


def _clear_artifacts(artifacts_dir: Path) -> None:
    """Remove only the files this simulation itself creates."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for child in artifacts_dir.glob("round_*"):
        if child.is_dir():
            shutil.rmtree(child)


def _scan_artifacts_for_known_pii(files: Sequence[Path], known: Sequence[str]) -> Dict[str, int]:
    """Harness check: do any real PII values from the local CSVs appear in exported files?"""
    leaks = 0
    for f in files:
        text = f.read_text(encoding="utf-8")
        leaks += sum(text.count(v) for v in known)
    return {"files_scanned": len(files), "pii_values_checked": len(known), "leaks": leaks}


def _build_tampered_payloads(legit: Dict[str, object], bank_a_csv: Path) -> List[Tuple[str, str]]:
    """Negative controls: payloads a misbehaving node might try to send."""
    sample = pd.read_csv(bank_a_csv, nrows=12, encoding="utf-8")

    leaky = dict(legit)
    leaky["customer_id"] = str(sample.loc[0, "customer_id"])
    leaky["pan_masked"] = str(sample.loc[0, "pan_masked"])

    with_rows = dict(legit)
    with_rows["records"] = sample.to_dict(orient="records")

    padded = dict(legit)
    padded["weights"] = list(legit["weights"]) + [0.123456789] * 400  # type: ignore[arg-type]

    nested = dict(legit)
    nested["weights"] = [{"customer_id": str(sample.loc[1, "customer_id"])}] + list(legit["weights"][1:])  # type: ignore[index]

    return [
        ("PII columns attached", json.dumps(leaky, default=str)),
        ("Raw records embedded", json.dumps(with_rows, default=str)),
        ("Padded/oversized weights", json.dumps(padded)),
        ("Record hidden in weights", json.dumps(nested)),
    ]


# --------------------------------------------------------------------------- #
# Core experiment
# --------------------------------------------------------------------------- #
def run_experiment(cfg: SimulationConfig) -> SimulationResult:
    res = SimulationResult(config=cfg)

    # 1) Data ---------------------------------------------------------------
    _say(cfg, "[1/5] Generating non-IID synthetic data (local CSVs include PII columns)")
    paths = generate_all(cfg.data_dir, seed=cfg.seed, n_per_node=cfg.n_per_node, n_test=cfg.n_test)
    frames = {name: load_dataset(p) for name, p in paths.items()}
    for name, df in frames.items():
        pos = int(df["is_risky"].sum())
        res.dataset_summary[name] = {
            "rows": len(df),
            "positives": pos,
            "patterns": sorted(set(df[PATTERN_COLUMN]) - {"normal"}),
            "pii_columns": [c for c in PII_COLUMNS if c in df.columns],
        }
        _say(
            cfg,
            f"   {name:<12} rows={len(df):<5} risky={pos:<4} "
            f"patterns={'+'.join(res.dataset_summary[name]['patterns']):<38} "  # type: ignore[arg-type]
            f"PII cols: {', '.join(res.dataset_summary[name]['pii_columns'])}",  # type: ignore[arg-type]
        )

    test_df = frames[GLOBAL_TEST_ID]
    X_test, y_test = split_xy(test_df)
    test_patterns = test_df[PATTERN_COLUMN].to_numpy()
    known_pii = [v for n in NODE_IDS for v in pii_values(frames[n])]

    dp = DPConfig(enabled=cfg.dp_noise > 0, clip_norm=cfg.dp_clip, noise_multiplier=max(cfg.dp_noise, 0.0))
    nodes = [LocalNode(n, paths[n], dp=dp, seed=cfg.seed + i) for i, n in enumerate(NODE_IDS)]

    # 2) Siloed baselines ---------------------------------------------------
    total_epochs = cfg.rounds * cfg.local_epochs
    _say(cfg, f"\n[2/5] Training siloed baselines ({total_epochs} local epochs each, no collaboration)")
    for node in nodes:
        model = node.fit_siloed(total_epochs)
        res.siloed[node.node_id] = evaluate_model(model, X_test, y_test, cfg.threshold)
        res.pattern_recall[f"{node.node_id} (siloed)"] = _pattern_recall(model, X_test, test_patterns, cfg.threshold)

    # 3) Federated training -------------------------------------------------
    dp_note = f"Gaussian DP ON (clip={cfg.dp_clip}, noise_multiplier={cfg.dp_noise})" if dp.enabled else "DP off"
    _say(cfg, f"\n[3/5] Federated training: {cfg.rounds} FedAvg rounds x {cfg.local_epochs} local epochs | {dp_note}")
    _clear_artifacts(cfg.artifacts_dir)
    server = FedAvgServer(N_FEATURES, [n.node_id for n in nodes])
    legit_example: Optional[Dict[str, object]] = None

    for r in range(1, cfg.rounds + 1):
        gw, gb = server.global_params()
        raw_payloads: List[str] = []
        for node in nodes:
            payload = node.local_update(gw, gb, cfg.local_epochs)
            legit_example = payload
            f = node.write_payload(payload, cfg.artifacts_dir / f"round_{r:02d}" / f"{node.node_id}.json")
            res.payload_files.append(f)
            raw_payloads.append(f.read_text(encoding="utf-8"))  # what the server "receives"
        reports = server.run_round(raw_payloads)
        res.audit_reports.extend((r, rep) for rep in reports)

        auc = evaluate_model(server.global_model(), X_test, y_test, cfg.threshold)["roc_auc"]
        res.auc_history.append(auc)
        n_pass = sum(rep.passed for rep in reports)
        if r == 1 or r % 5 == 0 or r == cfg.rounds:
            _say(cfg, f"   round {r:02d}/{cfg.rounds}  audits {n_pass}/{len(reports)} PASS  global ROC-AUC (eval only) = {auc:.4f}")

    final_model = server.global_model()
    res.federated = evaluate_model(final_model, X_test, y_test, cfg.threshold)
    res.pattern_recall["FedGuard (Global)"] = _pattern_recall(final_model, X_test, test_patterns, cfg.threshold)

    # 4) Privacy verification ----------------------------------------------
    res.pii_scan = _scan_artifacts_for_known_pii(res.payload_files, known_pii)

    probe = FedAvgServer(N_FEATURES, [n.node_id for n in nodes])
    assert legit_example is not None
    for name, raw in _build_tampered_payloads(legit_example, paths["bank_a"]):
        res.negative_controls.append((name, probe.receive(raw)))
    res.tampered_accepted = probe.num_accepted

    return res


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _fmt_metrics_row(label: str, m: Dict[str, float]) -> str:
    return f"{label:<22}{m['roc_auc']:>9.4f}{m['recall']:>10.4f}{m['precision']:>11.4f}{m['f1']:>9.4f}"


def print_report(res: SimulationResult) -> None:
    cfg = res.config
    bar = "=" * 74

    print(f"\n[4/5] RESULTS on global_test (mixed cross-institution set, threshold={cfg.threshold})")
    print(bar)
    print(f"{'Model':<22}{'ROC-AUC':>9}{'Recall':>10}{'Precision':>11}{'F1':>9}")
    print("-" * 74)
    for node_id in NODE_IDS:
        print(_fmt_metrics_row(f"{node_id} (siloed)", res.siloed[node_id]))
    print("-" * 74)
    print(_fmt_metrics_row("FedGuard (Global)", res.federated))
    print(bar)

    gain = res.federated["roc_auc"] - res.best_siloed_auc
    print(f"FedGuard ROC-AUC {res.federated['roc_auc']:.4f} vs best siloed {res.best_siloed_auc:.4f} "
          f"-> {gain:+.4f} ({'FedGuard WINS' if gain > 0 else 'no gain'})")

    print("\nRecall by risk pattern (which fraud types does each model actually catch?)")
    print("-" * 74)
    short = {"smurfing": "smurfing", "mule_hop": "mule_hop", "thin_file_default": "thin_file"}
    print(f"{'Model':<22}" + "".join(f"{short[p]:>14}" for p in RISK_PATTERNS))
    for label, rec in res.pattern_recall.items():
        print(f"{label:<22}" + "".join(f"{rec[p]:>14.3f}" for p in RISK_PATTERNS))

    # --- DPDP audit --------------------------------------------------------
    print(f"\n[5/5] DPDP ZERO-LEAKAGE AUDIT (server-side, every payload, every round)")
    print(bar)
    shown = res.audit_reports if cfg.verbose_audit else [x for x in res.audit_reports if x[0] == cfg.rounds]
    title = "all rounds" if cfg.verbose_audit else f"final round {cfg.rounds} (use --verbose-audit for all)"
    print(f"Payload audits - {title}")
    print(f"{'Round':<7}{'Node':<12}{'Status':<8}{'Payload bytes':>14}{'PII leaked':>12}")
    print("-" * 74)
    for rnd, rep in shown:
        print(f"{rnd:<7}{(rep.node_id or '?'):<12}{rep.status:<8}{rep.payload_bytes:>14}{rep.pii_leaked:>12}")

    total = len(res.audit_reports)
    n_pass = sum(r.passed for _, r in res.audit_reports)
    sizes = [r.payload_bytes for _, r in res.audit_reports]
    print("-" * 74)
    print(f"Payloads audited : {total}   PASS: {n_pass}   FAIL: {total - n_pass}")
    print(f"Payload size     : min {min(sizes)} B / max {max(sizes)} B (limit 4096 B) - weights + bias only")
    print(f"PII leaked       : {res.total_pii_leaked}  (schema allows only node_id, num_samples, weights, bias)")
    scan = res.pii_scan
    print(f"Ground-truth scan: {scan['pii_values_checked']} real customer_id/pan_masked values searched in "
          f"{scan['files_scanned']} exported files -> {scan['leaks']} found")

    print("\nNegative controls (tampered payloads a rogue node might send)")
    print(f"{'Attack':<28}{'Status':<8}{'Bytes':>8}{'PII markers':>13}  First violation")
    print("-" * 74)
    for name, rep in res.negative_controls:
        first = rep.violations[0] if rep.violations else "-"
        print(f"{name:<28}{rep.status:<8}{rep.payload_bytes:>8}{rep.pii_leaked:>13}  {first[:44]}")
    print(f"Tampered payloads accepted by aggregator: {res.tampered_accepted}/{len(res.negative_controls)}")
    print(bar)
    print(f"DPDP AUDIT VERDICT: {'PASS' if res.audit_passed else 'FAIL'}   |   "
          f"PII leaked = {res.total_pii_leaked + scan['leaks']}   |   raw rows shared = 0")


def parse_args(argv: Optional[Sequence[str]] = None) -> SimulationConfig:
    p = argparse.ArgumentParser(description="FedGuard: Siloed vs Federated (FedAvg) risk-model simulation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rounds", type=int, default=30, help="FedAvg communication rounds")
    p.add_argument("--local-epochs", type=int, default=1, help="local epochs per round")
    p.add_argument("--n-per-node", type=int, default=2500, help="rows per institution")
    p.add_argument("--n-test", type=int, default=4000, help="rows in global_test")
    p.add_argument("--threshold", type=float, default=0.5, help="decision threshold for Recall/F1")
    p.add_argument("--dp-noise", type=float, default=0.0, help="Gaussian noise multiplier (0 = DP off)")
    p.add_argument("--dp-clip", type=float, default=2.0, help="L2 clip norm for DP updates")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--verbose-audit", action="store_true", help="print every payload audit")
    a = p.parse_args(argv)
    return SimulationConfig(
        seed=a.seed, rounds=a.rounds, local_epochs=a.local_epochs, n_per_node=a.n_per_node,
        n_test=a.n_test, threshold=a.threshold, dp_noise=a.dp_noise, dp_clip=a.dp_clip,
        data_dir=a.data_dir, artifacts_dir=a.artifacts_dir, verbose_audit=a.verbose_audit,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = parse_args(argv)
    print("=" * 74)
    print(" FedGuard - Decentralized Federated Financial Risk Control Engine")
    print(" True FedAvg over NumPy Logistic Regression | DPDP zero-leakage auditor")
    print("=" * 74)
    res = run_experiment(cfg)
    print_report(res)
    return 0 if res.audit_passed and res.federated["roc_auc"] > res.best_siloed_auc else 1


if __name__ == "__main__":
    sys.exit(main())
