# FedGuard v2: Vertical Federated Risk Control (VFL + PSI)

> Banks and lenders each see a *different slice* of the same customers. FedGuard v2 aligns the overlapping
> customers with a keyed-hash Private Set Intersection, trains ONE non-linear risk model across the slices
> (SplitNN, vertical FL), judges it on a realistic ~1% fraud rate with PR-AUC and value-aware alert policies,
> personalizes it per institution so nobody loses recall on their own fraud type, and stress-tests it against
> a 30-day label delay and a mid-stream shift in fraud behaviour. No raw row, PAN or customer_id ever leaves an
> institution, and a wire auditor checks every inbound message.

Python 3.10+, `numpy`, `pandas`, `scikit-learn`, `pytest`. No deep-learning framework. The SplitNN, its
optimiser and its back-propagation are written in plain NumPy (and gradient-checked in the tests).

---

## 1. What changed from v1, and why

| v1 weakness | v2 fix | Code |
|---|---|---|
| Every institution held the same 12 columns (horizontal FL). | **Vertical FL**: each institution holds a different 5-column slice. Customers are aligned with a **keyed-hash PSI**; raw IDs and PANs are never exchanged. | `src/vfl_data.py`, `src/psi.py`, `src/institution.py` |
| Linear model only (a logistic regression cannot express cross-institution interactions). | **SplitNN**: private bottom encoders at each institution + an MLP at the coordinator, with a linear "wide" path per institution. | `src/splitnn.py` |
| 12% fraud and a hard-coded 0.5 threshold. | **0.9% fraud** (0.5-1.0% supported), **PR-AUC and FPR** next to ROC-AUC, Platt **calibration**, and **value-aware alerts** (`p x value >= review cost`). | `src/metrics.py` |
| Negative transfer: the global model was worse than a bank's own model on that bank's own fraud type. | **Personalization**: proximal local fine-tuning on the institution's full book + a **recall-floor blend** with its local specialist. | `src/personalize.py` |
| Static world. | **30-day label delay** and a **mid-simulation fraud shift**; static vs. delayed-label vs. instant-label strategies. | `src/drift.py` |

The v1 horizontal FedAvg demo is preserved unchanged (`run_simulation_v1.py`, `src/node.py`, `src/server.py`,
`tests/test_fedguard_v1.py`).

---

## 2. Architecture

```
   bank_a (5 cols)           bank_b (5 cols)            lender_c (5 cols)
   velocity / structuring    cross-bank transfer/hops   repayment / thin-file credit
   + customer_id, PAN        + customer_id, PAN         + customer_id, PAN      <- never leave the node
        |                          |                          |
        |  (1) PSI: token = HMAC-SHA256(session_key, PAN)[:16 bytes]; the key is shared by the
        |      institutions only. The coordinator never sees an ID and never holds the key.
        v                          v                          v
  +----------------------------------------------------------------------------+
  |  COORDINATOR  (untrusted matcher + label holder + top model)               |
  |   - intersects opaque tokens -> every institution gets the same row order  |
  |   - registry: tokens of confirmed fraud -> labels                          |
  |   - DPDP wire auditor on EVERY inbound message (PSI, registry, embeddings) |
  +----------------------------------------------------------------------------+
        ^  (2) per mini-batch, up:   embedding (8 floats) + linear skip score per customer
        |      per mini-batch, down: gradient w.r.t. that embedding
        |
   bottom encoders stay private;   top MLP + labels stay at the coordinator

  (3) personalization: each institution fine-tunes its own encoder + a private copy of the top model
      on its FULL book (shared + local-only customers), then blends in its local specialist
  (4) drift: labels arrive 30 days late; the model is re-fine-tuned each round on what has matured
```

### Why each piece exists
* **Vertical partition.** `bank_a` holds `txn_velocity_24h, pct_below_reporting_threshold, amount_cv, night_txn_share,
  distinct_payees_7d`; `bank_b` holds `pass_through_ratio, cross_bank_hops_72h, avg_dwell_time_hours,
  new_beneficiary_share, inbound_sources_24h`; `lender_c` holds `credit_history_months, missed_payments_12m,
  credit_utilization, debt_to_income, credit_enquiries_90d`. A person who banks at all three has a *different*
  `customer_id` at each; the PAN is the cross-institution key and only ever enters the PSI object.
* **A fourth, cross-institution typology (`layering`).** Fraudsters who are only *moderately* active in every slice
  at once. Busy-but-legitimate "bursts" (merchants, payment aggregators, stretched borrowers) look more extreme in
  any single slice, so an additive model cannot isolate layering; a model that sees all slices jointly can. This is
  what makes the non-linear model necessary rather than decorative (see the ablation below).
* **PSI security model.** Keyed hashing with a per-session key, an honest-but-curious coordinator. The tests show the
  tokens hide the PAN, a plain unkeyed SHA-256 is recoverable by dictionary attack while the keyed one is not, sessions
  are unlinkable, and an outsider with the wrong key joins nothing. If the coordinator colluded with an institution,
  the PAN space could be enumerated; production should use an OPRF / ECDH-based PSI (the interface is shaped for that swap).
* **Rare-event handling.** Each epoch uses every positive plus a fresh sample of 50 negatives per positive, which
  inflates predicted probabilities, so scores are Platt-calibrated on held-out customers before they are treated as risk.
* **Value-aware alerts.** Alert iff `p x transaction_value >= review_cost` (default INR 2,500 per alert). High-value
  transactions are screened harder, tiny ones are not worth an analyst. Net savings = value of fraud caught minus
  review cost of every alert.

---

## 3. Benchmark (default run: `py run_simulation.py`, seed 42, about 26 s)

Held-out evaluation: **60,000 shared customers, 541 fraud (0.90%, imbalance 1:110).** A random scorer has PR-AUC = 0.009.
Every model is scored on the same customers: a siloed model sees only its own slice, the joint model sees all three.

| Model | ROC-AUC | PR-AUC | FPR | Recall | Net savings (INR lakh) |
|---|---:|---:|---:|---:|---:|
| bank_a siloed v1 (LR, thr 0.5) | 0.658 | 0.180 | 2.18% | 0.275 | 84.2 |
| bank_b siloed v1 (LR, thr 0.5) | 0.656 | 0.163 | 3.59% | 0.296 | 71.3 |
| lender_c siloed v1 (LR, thr 0.5) | 0.670 | 0.091 | 4.00% | 0.288 | 43.5 |
| **VFL SplitNN (global)** | **0.947** | **0.470** | 1.30% | 0.627 | 286.4 |
| bank_a VFL + personalized | 0.933 | 0.372 | 1.38% | 0.575 | 271.5 |
| bank_b VFL + personalized | 0.888 | 0.245 | 1.44% | 0.427 | 227.4 |
| lender_c VFL + personalized | 0.925 | 0.269 | 1.55% | 0.494 | 261.0 |

The global model's PR-AUC is 2.6x the best siloed model's; the personalized models are 1.4x to 2.1x. ROC-AUC alone
understates how weak the siloed models are at this prevalence.

**Where the gains come from** (means over institutions where there are three):

| Step | ROC-AUC | PR-AUC | FPR | Recall | Net (INR lakh) |
|---|---:|---:|---:|---:|---:|
| 1 siloed v1, thr 0.5 | 0.662 | 0.144 | 3.26% | 0.287 | 66.3 |
| 2 + calibrated value-aware alerts | 0.662 | 0.144 | 0.36% | 0.193 | 92.8 |
| 3 + vertical FL, **linear** model | 0.897 | 0.112 | 1.78% | 0.377 | 219.9 |
| 4 + non-linear **SplitNN** | 0.947 | 0.470 | 1.30% | 0.627 | 286.4 |
| 5 + personalization | 0.915 | 0.295 | 1.46% | 0.498 | 253.3 |

Reading it: step 2 changes only the alert policy (identical ranking, so identical AUCs) and cuts false alarms by ~9x.
Step 3 shows that seeing all slices with a *linear* model lifts ROC-AUC but not PR-AUC, because additive scoring cannot
separate real fraud from busy-but-legitimate bursts. Step 4 is the non-linear gain (PR-AUC 0.112 -> 0.470). Step 5 is
*lower* than step 4 in aggregate PR-AUC by design: personalization deliberately favours the institution's own typology.

### Negative transfer and the personalization fix
Recall at a fixed 1% false-positive rate (apples to apples):

| Institution (own typology) | own recall: siloed / global / personalized | cross-institution recall: siloed / global / personalized |
|---|---|---|
| bank_a (smurfing) | 0.92 / 0.78 / 0.88 | 0.01 / 0.44 / 0.28 |
| bank_b (mule_hop) | 0.85 / 0.66 / 0.82 | 0.02 / 0.48 / 0.13 |
| lender_c (thin_file) | 0.73 / 0.55 / 0.76 | 0.02 / 0.52 / 0.25 |

* Joint training alone **costs each institution 0.17 own-typology recall on average** (negative transfer).
  Two causes: the joint model learns from the small PSI intersection only, and it must spend one false-positive budget
  across four typologies. More data does not remove the second cause (in our experiments a 5x larger intersection
  recovered only part of the gap).
* Personalization brings own-typology recall back to **-0.01 vs. the siloed specialist** while keeping cross-institution
  recall at **0.22 vs. 0.02** for a siloed model.
* **There is no free lunch**: at a fixed alert budget, own and cross-institution recall compete (global 0.48 -> personalized
  0.22). The recall-floor rule makes that trade explicit, bounded and validated: it picks the *smallest* blend weight whose
  own-typology recall on held-out customers is at least the specialist's.
* Robustness (seeds 1-3, default size, 9 institution-seed pairs): own-typology recall vs. siloed was **-0.16 (worst -0.23)**
  for the global model and **-0.03 (worst -0.08)** after personalization; cross-institution recall 0.46 (global) -> 0.25
  (personalized) vs. ~0.02 siloed. Validation contains only a few dozen own-typology positives, so the floor is respected
  on average but not to the last percentage point. Smaller populations (`--quick`) are noisier still.

### Delayed labels and concept drift
30-day label delay; on day 60 smurfing turns into "slow-drip" (lower velocity, randomised amounts, daytime) and mules hold
funds longer with more hops. PR-AUC on fresh traffic from the current regime:

| | pre-drift | trough | final (day 150) | back to 70% of pre-drift on day |
|---|---:|---:|---:|---:|
| static (never updated) | 0.449 | 0.109 | 0.155 | never |
| delayed labels (30 d) | 0.444 | 0.117 | 0.408 | 130 |
| instant labels (upper bound) | 0.440 | 0.127 | 0.423 | 90 |

The delayed model cannot know post-drift fraud before day 90 (drift day + label delay): its first post-drift labels
matured that day (5 positives), and it only recovers once enough have accumulated. The cost of label delay is measured
(40 days later than the instant-label bound), not assumed. Alerts in this section use a label-free rule (flag the top 1%
of traffic by score), so operating the model never waits for a label.

### DPDP wire audit (same run)
* PSI: intersection **60,000 / 60,000**, **0** misaligned rows; the coordinator saw 270,000 opaque tokens and **0** raw
  PAN / customer_id strings; an unkeyed-SHA-256 dictionary attack over every real PAN matched **0** tokens.
* **30,057 inbound messages audited, 30,057 PASS, 0 FAIL, PII leaked = 0.** Largest embedding message 18,432 bytes.
* 6 / 6 negative controls rejected (raw PANs in a PSI message, unregistered sender, `customer_id` attached to an
  embedding, NaN embedding, oversized batch, raw-feature-width message).
* Traffic: about 561 MB over training and personalization (embeddings and their gradients only).

---

## 4. Repository layout

```
fedguard/
|-- data/                     # auto-generated CSVs (git-ignored); v2 writes data/v2/
|-- artifacts/                # v1 weight payloads (git-ignored)
|-- src/
|   |-- vfl_data.py           # vertical world: slices, typologies, hard negatives, drift regime, event streams
|   |-- psi.py                # keyed-hash PSI (party + untrusted coordinator)
|   |-- institution.py        # an institution: private slice, labels, PSI party, local specialist
|   |-- splitnn.py            # NumPy SplitNN (bottom encoders, top MLP, Adam, wide path, party dropout)
|   |-- metrics.py            # ROC/PR-AUC, FPR, calibration, value-aware alerts, net savings
|   |-- personalize.py        # proximal fine-tuning + recall-floor blend
|   |-- drift.py              # label delay + concept drift simulation
|   |-- vfl_audit.py          # v2 DPDP wire auditor (PSI tokens, registry feed, embeddings)
|   |-- pipeline.py           # end-to-end v2 orchestration (importable)
|   `-- data_gen.py model.py node.py server.py    # v1 modules (still used for the v1-style baselines)
|-- tests/
|   |-- test_fedguard_v1.py   # 71 v1 tests (FedAvg, v1 auditor, DP)
|   |-- test_v2_data_psi.py            # vertical partition, class-imbalance generator, PSI alignment/security
|   |-- test_v2_models_metrics.py      # SplitNN gradients + non-linearity, PR-AUC/FPR, calibration, thresholds
|   |-- test_v2_personalization.py     # no-regret fine-tuning, recall floor, measured personalization gain
|   |-- test_v2_drift.py               # label maturity, blind window, adaptation, delay cost
|   |-- test_v2_audit_pipeline.py      # wire auditor, institution privacy, end-to-end guarantees, CLI
|   `-- conftest.py
|-- run_simulation.py         # v2 CLI: v1-style siloed vs. v2 VFL + personalized, drift, audit
|-- run_simulation_v1.py      # v1 horizontal FedAvg demo (unchanged)
`-- requirements.txt  .gitignore  README.md
```

---

## 5. Setup and run

### Windows (PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py run_simulation.py            # full v2 run, about 30 seconds
py run_simulation.py --quick    # smaller populations, about 20 seconds
py -m pytest -q                 # 191 tests, about 25 seconds
```
If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

### macOS / Linux
```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 run_simulation.py && python3 -m pytest -q
```

### Options
```
py run_simulation.py --seed 7 --fraud-rate 0.006      # realistic range is 0.005 - 0.010
py run_simulation.py --review-cost 5000               # alert only when p x value >= INR 5,000
py run_simulation.py --label-delay 45 --drift-day 50  # harsher label lag, earlier drift
py run_simulation.py --no-drift                       # skip the drift stage (about 15 s)
py run_simulation_v1.py                               # the old horizontal FedAvg demo
```
The run exits with code 0 only if the wire audit passes and the SplitNN beats every siloed baseline on PR-AUC.

---

## 6. Limitations (read before quoting numbers)

* **Synthetic data.** Absolute numbers show the mechanisms, not real-world performance. The non-linear gain exists
  because the generator contains a typology (`layering`) and look-alike negatives that are non-additive by design;
  real data may or may not behave that way.
* **Embeddings and gradients leak.** The wire auditor enforces format, size, schema and "no identifiers or records"; it cannot
  stop information being encoded in plausible-looking floats (feature reconstruction, label inference). v2 adds no
  differential privacy or secure aggregation to the VFL channel (v1's Gaussian DP applied to weight payloads, which v2
  no longer exchanges).
* **PSI is lightweight.** See the security model in section 2. It also reveals the intersection size to the coordinator.
* **Personalization is a trade, not a free gain.** It restores own-typology recall by giving back cross-institution recall,
  and the floor is estimated from a few dozen validation positives.
* **Joint scoring needs the customer to exist at every institution.** The model can score partially observed customers
  (party dropout + learned default embeddings), but evaluation here is on shared customers.
* **One synthetic drift event** and a fixed label delay; the "70% of pre-drift" recovery bar is a reporting convention.
* **Fixed alert policy inputs.** Value-aware thresholds assume calibrated probabilities and a constant review cost.
