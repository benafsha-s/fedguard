# FedGuard: Decentralized Federated Financial Risk Control Engine

> Independent banks and lenders collaboratively train **one** global risk model using **true Federated Averaging (FedAvg)**. They share only numeric weight updates: **zero raw rows, zero PII**. The global model beats every siloed institution at catching risk it has never seen locally.

Built for **Enigma 5.0 (PS 2)**. Python 3.10+, `numpy`, `pandas`, `scikit-learn`, `pytest`. No deep-learning framework.

---

## 1. Problem alignment

Every institution sees only a slice of the same customer's financial behaviour:

| Institution | What it sees | What it is blind to |
|---|---|---|
| `bank_a` | **Smurfing**: high transaction velocity, fragmented amounts just under reporting thresholds | Cross-bank mule hops, repayment risk |
| `bank_b` | **Cross-bank money-mule hops**: fast pass-through, short dwell time, many bank hops | Smurfing, thin-file credit risk |
| `lender_c` | **Thin-file credit defaults**: short history, missed payments, high leverage | Both fraud typologies |

Under India's **DPDP Act**, pooling raw customer data across institutions is legally restricted and commercially unacceptable. So each siloed model has blind spots. FedGuard removes them **without moving a single customer record**.

**Goal:** prove that a federated global model outperforms *every* siloed model on a mixed, cross-institution risk set, while a server-side auditor proves nothing but weights ever left a node.

---

## 2. Architecture

```
   bank_a (smurfing)        bank_b (mule hops)        lender_c (thin-file)
 +--------------------+   +--------------------+   +--------------------+
 | private CSV        |   | private CSV        |   | private CSV        |
 | customer_id, PAN*  |   | customer_id, PAN*  |   | customer_id, PAN*  |
 | -> PII dropped on  |   | -> PII dropped on  |   | -> PII dropped on  |
 |    load            |   |    load            |   |    load            |
 | local SGD (NumPy   |   | local SGD (NumPy   |   | local SGD (NumPy   |
 | logistic regr.)    |   | logistic regr.)    |   | logistic regr.)    |
 | + optional DP noise|   | + optional DP noise|   | + optional DP noise|
 +---------+----------+   +---------+----------+   +---------+----------+
           |                        |                        |
           |   JSON: {node_id, num_samples, weights, bias}    |
           +------------------------+------------------------+
                                    |
                                    v
        +--------------------------------------------------------------+
        |                       FEDGUARD SERVER                        |
        |                                                              |
        |  1. DPDP Zero-Leakage Auditor (every payload, every round)   |
        |     - strict schema: only node_id/num_samples/weights/bias   |
        |     - byte-size limit, types, ranges, dimension, registry    |
        |     - PII markers (PAN, customer_id, e-mail, phone, Aadhaar) |
        |       and nested "raw records"                               |
        |        FAIL -> dropped, never aggregated                     |
        |        PASS -> accepted                                      |
        |                                                              |
        |  2. Sample-weighted FedAvg                                   |
        |        w = sum_k (n_k / N) * w_k    b = sum_k (n_k / N) * b_k|
        +------------------------------+-------------------------------+
                                       |
                    global (w, b) broadcast to all nodes
                                       |
                                  next round
```
\* `pan_masked` is a synthetic masked PAN such as `QWXRT****K`. No real data is used anywhere.

### Why logistic regression and not Isolation Forest?
FedAvg needs a **parameter vector** that can be averaged. A tree ensemble has no such vector, so "averaging" two Isolation Forests is meaningless. A NumPy logistic regression with L2 regularisation exports a real weight vector and bias, so the server performs genuine, mathematically defined FedAvg.

### Non-IID setup
All nodes share one feature schema (12 behavioural features, standardised with **fixed public domain baselines**, not statistics computed from any node's data). Each node's *labels* cover exactly one risk typology (label-distribution skew), which is the hard, realistic case for federated learning. `global_test` is a held-out mixed set with all three typologies; no node or server ever trains on it.

---

## 3. Privacy and DPDP compliance layer

**Node side (`src/node.py`)**
- PII columns are dropped the moment the CSV is read; only the numeric feature matrix and labels stay in memory.
- Export is exactly `{"node_id", "num_samples", "weights", "bias"}` (about 310 bytes).
- Optional **Gaussian differential privacy** on exported weights (`--dp-noise`): the update `(trained - received global)` is L2-clipped to `clip_norm`, then `N(0, (noise_multiplier * clip_norm)^2)` noise is added.

**Server side (`src/server.py`): DPDP Zero-Leakage Auditor.** Every payload (raw JSON) is checked for:

| Check | Rejects |
|---|---|
| Valid JSON, no duplicate keys, object at top level | malformed / ambiguous payloads |
| Strict schema (exact 4 keys) | any extra field, e.g. `customer_id`, `pan_masked`, `records` |
| Payload byte size (default limit 4096 B) | embedded rows, padded weights |
| Types and ranges | bool/float `num_samples`, NaN/Inf, absurd magnitudes |
| `weights` is a flat numeric list of the model dimension | nested dicts / records hidden inside `weights` |
| Registered `node_id`, one submission per round | unknown or replaying nodes |
| PII scan of every key and string (PAN, masked PAN, customer ID, e-mail, phone, Aadhaar, forbidden field names) | PII in any field, at any depth |

Only payloads that **PASS** reach FedAvg. The simulation also runs a ground-truth scan (all 15,000 real `customer_id` / `pan_masked` values searched for in every exported file) and fires four tampered "rogue node" payloads at the server.

---

## 4. Benchmark

Default run (`py run_simulation.py`, seed 42): 3 nodes x 2,500 rows (12% risky), `global_test` = 4,000 rows (24% risky, 8% per typology), 30 FedAvg rounds x 1 local epoch. Siloed baselines get the **same total number of epochs** (30). Threshold 0.5.

| Model | ROC-AUC | Recall | Precision | F1 |
|---|---:|---:|---:|---:|
| `bank_a` (siloed) | 0.6762 | 0.3563 | 0.6746 | 0.4663 |
| `bank_b` (siloed) | 0.6781 | 0.3427 | 0.6620 | 0.4516 |
| `lender_c` (siloed) | 0.6549 | 0.3344 | 0.6687 | 0.4458 |
| **FedGuard (Global)** | **0.9167** | **0.7260** | **0.7291** | **0.7276** |
| *Pooled raw data (reference only: illegal under DPDP)* | *0.9168* | *0.8240* | *0.6052* | *0.6978* |

Recall by risk pattern: each siloed model catches almost only its own typology.

| Model | smurfing | mule_hop | thin_file |
|---|---:|---:|---:|
| `bank_a` (siloed) | 0.953 | 0.072 | 0.044 |
| `bank_b` (siloed) | 0.041 | 0.931 | 0.056 |
| `lender_c` (siloed) | 0.028 | 0.053 | 0.922 |
| **FedGuard (Global)** | **0.747** | **0.719** | **0.713** |

DPDP audit (same run): **90 / 90 payloads PASS**, payload size 307 to 333 bytes, **PII leaked = 0**, 4 / 4 tampered payloads rejected and never aggregated.

**Reading the results honestly**
- Across seeds 0 to 9 the ROC-AUC gap over the best siloed model was +0.24 to +0.26, and in the default run FedGuard's ROC-AUC matches the pooled-data model's (0.9167 vs 0.9168). That is the point: FedAvg gives up essentially nothing in ranking quality by never pooling data.
- At a fixed 0.5 threshold, FedAvg's recall is lower and precision higher than the pooled model's (see table). FedAvg with label-skewed nodes drifts toward a more conservative bias, and more local epochs make this worse. The default of **1 local epoch per round** keeps it small; you would tune the threshold per deployment.
- The data is **synthetic**. Absolute numbers show the mechanism, not real-world performance.

**Effect of differential privacy** (same data, `--dp-noise`, `--dp-clip 2.0`):

| noise multiplier | 0 (off) | 0.05 | 0.1 | 0.2 | 0.5 |
|---|---:|---:|---:|---:|---:|
| FedGuard ROC-AUC | 0.9167 | 0.9135 | 0.9032 | 0.8699 | 0.7918 |

A clear privacy/utility trade-off: more noise costs ROC-AUC, but in this sweep FedGuard stays ahead of every siloed model (best siloed: 0.678).

---

## 5. Repository layout

```
fedguard/
├── data/                  # auto-generated local CSVs (git-ignored)
├── artifacts/             # exported weight-only JSON payloads (git-ignored)
├── src/
│   ├── __init__.py
│   ├── data_gen.py        # non-IID synthetic data generator (+ PII columns)
│   ├── model.py           # pure NumPy logistic regression (L2, warm start)
│   ├── node.py            # local institution trainer + optional DP noise
│   └── server.py          # DPDP auditor + sample-weighted FedAvg aggregator
├── tests/
│   └── test_fedguard.py   # 71 tests: FedAvg math, audit pass/fail, DP, federated > siloed
├── run_simulation.py      # end-to-end CLI demo
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 6. Setup and run

### Windows (PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py run_simulation.py
py -m pytest -q
```
If PowerShell blocks activation, run this once in the same window and retry:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 run_simulation.py
python3 -m pytest -q
```

### CLI options
```
py run_simulation.py --rounds 30 --local-epochs 1 --seed 42
py run_simulation.py --dp-noise 0.1 --dp-clip 2.0      # enable Gaussian DP
py run_simulation.py --verbose-audit                   # print every payload audit
py run_simulation.py --n-per-node 5000 --n-test 8000
```
The simulation exits with code `0` only if FedGuard beats the best siloed ROC-AUC **and** the DPDP audit passes.

---

## 7. Limitations

- **Synthetic data.** Real transaction graphs and bureau data are messier. This repo demonstrates the mechanism and the privacy guardrails.
- **Shared feature schema.** This is horizontal federated learning: all institutions must agree on the same engineered features.
- **Lightweight DP.** Clipping plus Gaussian noise on the update is DP-FedAvg-style, but there is **no formal (epsilon, delta) accountant** across rounds, so no epsilon is claimed.
- **The auditor is a guardrail, not legal certification.** It enforces schema, size and PII-pattern checks. It cannot detect information encoded inside plausible-looking floats (model inversion or membership inference); that needs secure aggregation and formal DP on top.
- **Linear model.** Chosen so FedAvg is mathematically exact. Non-linear interactions across typologies are out of scope.
