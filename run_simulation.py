"""FedGuard v2 simulation: vertical FL + PSI, SplitNN, rare-event metrics,
personalization, delayed labels and concept drift.

Usage (Windows PowerShell):   py run_simulation.py
Usage (macOS / Linux):        python3 run_simulation.py

Useful flags:  --quick  --seed 42  --no-drift  --review-cost 2500  --fraud-rate 0.009
The previous horizontal FedAvg demo is still available as run_simulation_v1.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from src.drift import STRATEGIES, DriftConfig, DriftResult
from src.metrics import LAKH, OperatingPoint
from src.pipeline import V2Config, V2Result, run_v2
from src.vfl_data import OWN_PATTERN, PARTIES, PATTERNS

WIDTH = 78
SHORT = {"smurfing": "smurfing", "mule_hop": "mule_hop", "thin_file_default": "thin_file", "layering": "layering"}


def _line(ch: str = "-") -> None:
    print(ch * WIDTH)


def _main_row(label: str, m: OperatingPoint) -> str:
    return (f"{label:<34}{m.roc_auc:>8.3f}{m.pr_auc:>8.3f}{m.fpr * 100:>7.2f}%"
            f"{m.recall:>8.3f}{m.net_savings_inr / LAKH:>11.1f}")


def _mean_point(points: Sequence[OperatingPoint]) -> Dict[str, float]:
    return {k: float(np.mean([getattr(p, k) for p in points]))
            for k in ("roc_auc", "pr_auc", "fpr", "recall", "net_savings_inr")}


def _abl_row(label: str, d: Dict[str, float]) -> str:
    return (f"{label:<34}{d['roc_auc']:>8.3f}{d['pr_auc']:>8.3f}{d['fpr'] * 100:>7.2f}%"
            f"{d['recall']:>8.3f}{d['net_savings_inr'] / LAKH:>11.1f}")


def _model_rows(res: V2Result):
    m = res.models
    rows = []
    for p in PARTIES:
        rows.append((f"{p} siloed v1 (LR, thr 0.5)", m[f"siloed_v1:{p}"]))
    rows.append(("VFL SplitNN (global)", m["vfl_splitnn"]))
    for p in PARTIES:
        rows.append((f"{p} VFL + personalized", m[f"personalized:{p}"]))
    return rows


def print_drift(d: DriftResult) -> None:
    c = d.config
    print(f"\nDELAYED LABELS + CONCEPT DRIFT  (label delay {c.label_delay_days} days; on day {c.drift_day} "
          f"smurfing and mule behaviour mutate)")
    _line("=")
    print(f"{'':<14}{'PR-AUC':^23}{'Recall @1% alert budget':^25}{'Post-drift labels':^16}")
    print(f"{'Day  Regime':<14}{'static delayed instant':^23}{'static delayed instant':^25}{'delayed instant':^16}")
    _line()
    for r in d.rounds:
        print(f"{r.day:<5d}{r.regime:<9s}"
              f"{r.pr_auc['static']:>7.3f}{r.pr_auc['delayed']:>8.3f}{r.pr_auc['instant']:>8.3f}"
              f"{r.recall_at_budget['static']:>9.2f}{r.recall_at_budget['delayed']:>8.2f}"
              f"{r.recall_at_budget['instant']:>8.2f}"
              f"{r.matured_post_drift_positives['delayed']:>10d}{r.matured_post_drift_positives['instant']:>8d}")
    _line()
    print(f"{'PR-AUC summary':<22}{'pre-drift':>11}{'trough':>9}{'final':>9}{'recovered on day*':>20}")
    for s in STRATEGIES:
        rd = d.recovery_day(s, 0.7)
        print(f"{s:<22}{d.pre_drift_mean(s):>11.3f}{d.trough(s):>9.3f}{d.final(s):>9.3f}"
              f"{(str(rd) if rd is not None else 'never'):>20}")
    first = c.drift_day + c.label_delay_days
    print(f"* first round at 70% of the pre-drift PR-AUC. 'delayed' cannot learn post-drift fraud before "
          f"day {first}")
    print("  (drift day + label delay); 'instant' is the unattainable no-delay upper bound, 'static' never adapts.")


def print_audit(res: V2Result) -> None:
    psi = res.psi
    assert psi is not None
    print("\nDPDP ZERO-LEAKAGE WIRE AUDIT  (v2: what actually crosses institution boundaries)")
    _line("=")
    print(f"PSI: {len(psi.set_sizes)} institutions blinded their customer sets -> intersection "
          f"{psi.intersection_size} of {psi.expected_intersection} expected, misaligned rows: {psi.alignment_errors}")
    print(f"Coordinator saw {psi.transcript_tokens} opaque tokens; raw PAN / customer_id found in transcript: "
          f"{psi.transcript_pii_matches}")
    print(f"Dictionary attack with unkeyed SHA-256 of every real PAN matched {psi.unkeyed_hash_matches} tokens "
          f"(keyed hash holds)")
    print(f"\n{'Message kind':<14}{'Audited':>10}{'PASS':>10}{'FAIL':>8}{'Max bytes':>12}{'PII leaked':>12}")
    _line()
    for kind, st in res.wire_stats.items():
        print(f"{kind:<14}{st['messages']:>10.0f}{st['passed']:>10.0f}{st['failed']:>8.0f}"
              f"{st['max_bytes']:>12.0f}{st['pii_leaked']:>12.0f}")
    tot = res.wire_total
    _line()
    print(f"{'TOTAL':<14}{tot['messages']:>10.0f}{tot['passed']:>10.0f}{tot['failed']:>8.0f}"
          f"{tot['max_bytes']:>12.0f}{tot['pii_leaked']:>12.0f}")
    print(f"Training + personalization traffic: {tot['total_bytes'] / 1e6:.0f} MB "
          f"(embeddings and their gradients only; no rows, no labels, no raw features)")
    print("\nNegative controls (messages a rogue institution might send)")
    print(f"{'Attack':<32}{'Status':<8}{'PII markers':>12}  First violation")
    _line()
    for name, rep in res.negative_controls:
        print(f"{name:<32}{rep.status:<8}{rep.pii_leaked:>12}  {rep.violations[0][:36]}")
    _line("=")
    print(f"DPDP AUDIT VERDICT: {'PASS' if res.audit_passed else 'FAIL'}   |   PII leaked = "
          f"{int(tot['pii_leaked'] + psi.transcript_pii_matches)}   |   raw rows shared = 0   |   "
          f"attacks rejected = {sum(not r.passed for _, r in res.negative_controls)}/{len(res.negative_controls)}")


def print_report(res: V2Result) -> None:
    cfg = res.config
    cb = res.class_balance["eval_test"]
    prev = cb["prevalence"]
    C = cfg.review_cost_inr

    print(f"\n[7/7] RESULTS on {cb['n']:.0f} held-out shared customers: {cb['n_pos']:.0f} fraud "
          f"({prev * 100:.2f}%, imbalance 1:{cb['imbalance_ratio']:.0f})")
    print(f"A random scorer has PR-AUC = prevalence = {prev:.3f}. Net = value of fraud caught - INR {C:,.0f} per alert (L = lakh = 100,000).")
    _line("=")
    print(f"{'Model':<34}{'ROC-AUC':>8}{'PR-AUC':>8}{'FPR':>8}{'Recall':>8}{'Net(INR L)':>11}")
    _line()
    rows = _model_rows(res)
    for i, (label, m) in enumerate(rows):
        if i in (3, 4):
            _line()
        print(_main_row(label, m))
    _line("=")
    print("Policies: v1 siloed = class-weighted LR at fixed threshold 0.5. VFL rows = Platt-calibrated risk with "
          "value-aware alerts (p x value >= cost).")

    print("\nRecall by fraud typology at each model's operating point")
    _line()
    print(f"{'Model':<34}" + "".join(f"{SHORT[p]:>11}" for p in PATTERNS))
    for label, m in rows:
        print(f"{label:<34}" + "".join(f"{m.pattern_recall[p]:>11.3f}" for p in PATTERNS))

    print(f"\nRecall by typology at a FIXED {cfg.fpr_budget * 100:.0f}% false-positive rate (apples-to-apples)")
    _line()
    print(f"{'Model':<34}" + "".join(f"{SHORT[p]:>11}" for p in PATTERNS))
    for label, m in rows:
        print(f"{label:<34}" + "".join(f"{m.pattern_recall_at_1pct_fpr[p]:>11.3f}" for p in PATTERNS))

    # ---- negative transfer ------------------------------------------------------------
    nt = res.negative_transfer_table()
    print(f"\nNEGATIVE-TRANSFER CHECK: own-typology recall vs mean cross-institution recall @ {cfg.fpr_budget * 100:.0f}% FPR")
    _line()
    print(f"{'':<24}{'own-typology recall':^27}{'cross-institution recall':^27}")
    print(f"{'Institution (typology)':<24}" + "".join(f"{x:>9}" for x in ("siloed", "global", "personal")) * 2)
    for r in nt:
        print(f"{r['party'] + ' (' + SHORT[r['pattern']] + ')':<24}"
              f"{r['own_siloed']:>9.2f}{r['own_global']:>9.2f}{r['own_personalized']:>9.2f}"
              f"{r['cross_siloed']:>9.2f}{r['cross_global']:>9.2f}{r['cross_personalized']:>9.2f}")
    avg = lambda k: float(np.mean([r[k] for r in nt]))  # noqa: E731
    g_gap, p_gap = avg("own_global") - avg("own_siloed"), avg("own_personalized") - avg("own_siloed")
    _line()
    print(f"Own-typology recall vs siloed: joint model {g_gap:+.2f}"
          f"{' (negative transfer)' if g_gap < -0.02 else ''}, personalized {p_gap:+.2f}.")
    print(f"Cross-institution recall: siloed {avg('cross_siloed'):.2f} -> personalized {avg('cross_personalized'):.2f} "
          f"(global, no personalization: {avg('cross_global'):.2f}).")
    print("Own and cross-institution recall compete for one alert budget; the recall floor makes the trade explicit.")
    print("So aggregate PR-AUC of a personalized model is lower than the global model's by design (see steps 4 vs 5).")

    # ---- ablation -----------------------------------------------------------------------
    m = res.models
    print("\nWHERE THE GAINS COME FROM (means over institutions where there are three)")
    _line("=")
    print(f"{'Step':<34}{'ROC-AUC':>8}{'PR-AUC':>8}{'FPR':>8}{'Recall':>8}{'Net(INR L)':>11}")
    _line()
    print(_abl_row("1 siloed v1, thr 0.5", _mean_point([m[f"siloed_v1:{p}"] for p in PARTIES])))
    print(_abl_row("2 + calibrated value-aware alerts", _mean_point([m[f"siloed_cal:{p}"] for p in PARTIES])))
    print(_abl_row("3 + vertical FL, LINEAR model", _mean_point([m["vfl_linear"]])))
    print(_abl_row("4 + non-linear SplitNN", _mean_point([m["vfl_splitnn"]])))
    print(_abl_row("5 + personalization", _mean_point([m[f"personalized:{p}"] for p in PARTIES])))
    _line("=")
    tr = res.training
    print(f"SplitNN trained on {tr['train_rows']} PSI-aligned customers ({tr['train_positives']} fraud), "
          f"best epoch {tr['best_epoch']}, validation PR-AUC {tr['best_val_pr_auc']:.3f}.")
    for p, rep in res.personalization.items():
        print(f"  {p:<9} fine-tune {'kept' if rep.finetune_accepted else 'rolled back'} (epoch {rep.finetune_epoch}), "
              f"lambda {rep.lam:.2f}, validation own recall: specialist {rep.own_recall_val_specialist:.2f}, "
              f"global {rep.own_recall_val_global:.2f}, personalized {rep.own_recall_val_personalized:.2f}")

    if res.drift is not None:
        print_drift(res.drift)
    print_audit(res)
    total = sum(res.timings.values())
    print("\nStage timings (s): " + ", ".join(f"{k} {v:.1f}" for k, v in res.timings.items()) + f"  | total {total:.0f}")


def parse_args(argv: Optional[Sequence[str]] = None) -> V2Config:
    p = argparse.ArgumentParser(description="FedGuard v2: VFL + PSI + SplitNN + personalization + drift")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true", help="smaller populations (about 3x faster, noisier)")
    p.add_argument("--n-shared", type=int, default=None, help="customers at all three institutions")
    p.add_argument("--n-local", type=int, default=None, help="local-only customers per institution")
    p.add_argument("--n-test", type=int, default=None, help="held-out evaluation customers")
    p.add_argument("--fraud-rate", type=float, default=0.009, help="fraud prevalence (realistic: 0.005-0.010)")
    p.add_argument("--review-cost", type=float, default=2500.0, help="INR cost of reviewing one alert")
    p.add_argument("--no-drift", action="store_true", help="skip the delayed-label / drift simulation")
    p.add_argument("--label-delay", type=int, default=30, help="days until a fraud label is confirmed")
    p.add_argument("--drift-day", type=int, default=60, help="day on which fraud behaviour shifts")
    p.add_argument("--data-dir", type=Path, default=Path("data/v2"), help="where the synthetic CSVs are written")
    a = p.parse_args(argv)

    n_shared, n_local, n_test = (24000, 12000, 30000) if a.quick else (60000, 30000, 60000)
    drift = DriftConfig(seed=a.seed, label_delay_days=a.label_delay, drift_day=a.drift_day,
                        fraud_rate=a.fraud_rate)
    if a.quick:
        drift.events_per_day, drift.archive_events, drift.eval_events = 400, 40000, 20000
    return V2Config(
        seed=a.seed, n_shared=a.n_shared or n_shared, n_local=a.n_local or n_local,
        n_test=a.n_test or n_test, fraud_rate=a.fraud_rate, review_cost_inr=a.review_cost,
        run_drift=not a.no_drift, drift=drift, data_dir=a.data_dir)


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = parse_args(argv)
    print("=" * WIDTH)
    print(" FedGuard v2 - Vertical FL + PSI | SplitNN | rare-event risk | personalization | drift")
    print("=" * WIDTH)
    res = run_v2(cfg)
    print_report(res)
    best_siloed = max(res.models[f"siloed_v1:{p}"].pr_auc for p in PARTIES)
    ok = res.audit_passed and res.models["vfl_splitnn"].pr_auc > best_siloed
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
