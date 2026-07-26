# FedHetX: Separating Signal from Noise in Federated Feature Attributions

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![Framework: NumPy | scikit-learn | SHAP](https://img.shields.io/badge/Framework-NumPy%20%7C%20scikit--learn%20%7C%20SHAP-orange.svg)](https://numpy.org/)
[![Status: Submitted to AAAI 2027](https://img.shields.io/badge/Conference-AAAI%202027%20Submission-purple.svg)](https://aaai.org/)

Code and data for **"Federated Explanations Are a Meta-Analysis: Separating
Signal from Noise in Client Disagreement"** (AAAI-27 submission).

Every number in the paper comes from a file in [`results/`](results/). Nothing is
hand-entered, and every script is explicitly seeded — re-running the synthetic
suite regenerates its output files byte-for-byte identically. (The one exception
is `server_ms_per_round` in `e8_cost.json`, which is a wall-clock measurement and
varies with machine load.) This README tells you how to check that, with or
without running anything.

---

## Start here (reviewers)

Three ways to check the paper, in increasing order of effort. **The first two
need no installation at all.**

### 1. Look at the results — 10 seconds, no install

Open this file in any browser:

```
dashboard/index.html
```

Double-click it, or drag it into a browser tab. It is a single self-contained
offline page (~80 KB) with no server, no internet, and no dependencies. It walks
through the paper's argument in eight panels, and **every figure is drawn from
the released `results/*.json` files**, so what you see is what the experiments
produced.

The dashboard deliberately includes the datasets and targets where our method
**loses** to the baseline — see *Honest scope* below.

### 2. Check a specific number — no install

All experiment outputs are plain JSON in [`results/`](results/). For example,
the headline real-data claim (Adult, Spearman ρ = 0.77 vs 0.28):

```bash
python -c "import json; d=json.load(open('results/oracle_i2_adult.json'))['multiseed']; print(d)"
```

The [claim → command → artifact](#which-command-produces-which-paper-claim)
table below maps each paper result to the file it came from.

### 3. Reproduce from scratch — ~2 hours, CPU only

```bash
python -m venv .venv
.venv/Scripts/activate                  # Windows
# source .venv/bin/activate             # macOS / Linux
pip install -r fedhetx/requirements.txt

make reproduce                          # everything except compiling the paper
```

Run all commands **from the repository root**, so that `from fedhetx import ...`
resolves to this package.

> **The pins are load-bearing.** `numpy` must stay `<2` (SHAP calls
> `np.obj2sctype`, removed in NumPy 2.0) and `shap` must be `0.44.0` (later 0.5x
> releases changed `KernelExplainer` internals and do not reproduce our numbers).
> Install into a clean virtual environment. See
> [`fedhetx/ENVIRONMENT.md`](fedhetx/ENVIRONMENT.md) for exact hardware and OS.

No `make`? Run the same stages directly:

```bash
python -m pytest -q                      # 10 estimator correctness tests   (~2 s)
python fedhetx/run_experiments.py        # synthetic Q1, Q2, (R,B) sweep
python fedhetx/deep_experiments.py       # deep battery E4-E8, cost model
python fedhetx/real_data_experiment.py   # Adult, injected-shift recovery (Q3)
python fedhetx/adult_natural.py          # Adult, natural heterogeneity
python fedhetx/bank_experiment.py        # Bank Marketing, K=11
python fedhetx/heart_experiment.py       # UCI Heart, K=4
python fedhetx/femnist_experiment.py     # MNIST FedAvg MLP + Integrated Gradients
python fedhetx/oracle_i2.py              # cross-dataset grid: Adult
python fedhetx/bank_oracle_i2.py         #                     Bank
python fedhetx/heart_oracle_i2.py        #                     Heart
python fedhetx/make_figures.py           # regenerate every figure
python fedhetx/make_figures2.py
```

### How long it actually takes

Measured on the reference machine (AMD Ryzen 5 5600H, 6 cores, CPU only). The
KernelSHAP audits dominate; everything else is seconds.

| Stage | Command | Time |
|---|---|---|
| Tests | `make test` | ~2 s |
| Synthetic suite (Q1, Q2, R/B sweep, E4–E8) | `make synthetic` | ~3 min |
| Real-data audits (Adult, Bank, Heart, FedAvg, MNIST) | `make real` | ~45 min |
| Cross-dataset grid (supplement Table 1) | `make grid` | ~55 min |
| Figures | `make figures` | ~30 s |
| **Everything above** | **`make reproduce`** | **~2 h** |

Seed-parallel scripts run fastest thread-pinned, so five workers don't fight
over six cores:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 make grid
```

`make all` additionally compiles the manuscript, and needs LaTeX plus the
`Paper/` directory (not included in the anonymous supplement). Reviewers want
`make reproduce`.

---

## Which command produces which paper claim

| Paper artifact | Command | Output |
|---|---|---|
| **Table 1** — Q1 recovery (bias, RMSE, AUROC) | `python fedhetx/run_experiments.py` | `results/q1.json` |
| **Figure 2** — Proposition 1, identified set | `python fedhetx/deep_experiments.py` | `results/e4_nonident.json` |
| **Figure 3** — Q2 small-*K* truncation + coverage | `python fedhetx/run_experiments.py` | `results/q2.json` |
| **Figure 4** — Q3 Adult real-data audit | `python fedhetx/real_data_experiment.py` | `results/adult_real.json` |
| **Supplement Table 1** — cross-dataset grid | `make grid` | `results/oracle_i2_{adult,bank,heart}.json`, `adult_kruskal.json` |
| Bank higher-budget re-run | `R=5 B=10 OUT=oracle_i2_bank_R5B10.json python fedhetx/bank_oracle_i2.py` | `results/oracle_i2_bank_R5B10.json` |
| MNIST vision audit | `python fedhetx/femnist_experiment.py` | `results/mnist_fedavg_ig.json` |
| Communication / runtime cost | `python fedhetx/deep_experiments.py` | `results/e8_cost.json` |
| Coalition-budget sensitivity (both arms) | `python fedhetx/remaining_experiments.py m` | `results/capgain_matched.json`, `m_sweep.json` |

A fuller table, including every supplementary experiment, is in
[`fedhetx/README.md`](fedhetx/README.md).

---

## The problem, in one figure

When clients in a federated network compute local feature attributions for a
shared model, those explanations disagree. Existing pipelines either **average**
the disagreement away (treating it as noise) or **report its raw dispersion**
(treating it as genuine population shift).

<p align="center">
  <img src="figs/fig_nonident.png" width="750" alt="Unidentifiability of single-point explanations"/>
  <br>
  <em>Proposition 1. From one point attribution per client (left), true heterogeneity τ² cannot be separated from local sampling noise v<sub>k</sub> and explainer Monte-Carlo noise. Both readings are consistent with the same data. FedHetX restores identifiability with a lightweight local replication protocol (right).</em>
</p>

Observed client attributions decompose into three sources:

```math
\hat{\phi}_{k,j} = \theta_j + \eta_{k,j} + \varepsilon_{k,j} + \xi_{k,j}
```

- **θⱼ** — the true consensus attribution for feature *j*
- **ηₖ ~ N(0, τ²)** — genuine cross-client heterogeneity ← *the thing we want*
- **εₖ ~ N(0, vₖ)** — finite-sample noise from limited local data
- **ξₖ ~ N(0, σ²ₐₗ𝗀)** — Monte-Carlo noise from the explainer

The server sees only the sum, so τ² is **unidentifiable**. FedHetX has each
client run *R* explainer reseeds and *B* local bootstraps to estimate its own
within-client variance vₖ, which makes the decomposition solvable by REML:

```math
I^2_j = \frac{\tau_j^2}{\tau_j^2 + v_{\text{typical}, j}}
```

Each client transmits **2d + 1 floats** (φ̂ₖ, v̂ₖ, nₖ) with **zero extra
communication rounds** — 41 numbers for a 20-feature model, a 2.05× payload
overhead. Server-side REML plus Knapp–Hartung intervals take ~52 ms at *K* = 20.

---

## Results

### Synthetic federations (ground truth known by construction)

| Estimator | Bias | AUROC |
|---|---|---|
| Naive dispersion | +0.152 | 0.651 |
| **FedHetX (REML)** | **+0.007** | **0.878** |
| Oracle (true vₖ) | +0.001 | 0.922 |

400 replications, *K* = 20, *d* = 20 — `results/q1.json`.

### Real data

<p align="center">
  <img src="figs/fig_adult.png" width="850" alt="FedHetX on Adult Census Income"/>
  <br>
  <em>Adult Census, 10 occupational silos. Naive cross-client dispersion (red) overstates disagreement on noisy features such as capital-gain; FedHetX (blue) isolates the signal fraction I².</em>
</p>

<p align="center">
  <img src="figs/fig_mnist.png" width="820" alt="MNIST FedAvg Integrated Gradients audit"/>
  <br>
  <em>MNIST, FedAvg MLP (25 rounds, 0.927 accuracy), K=10 non-IID Dirichlet partitions, Integrated Gradients over 7×7 superpixels. Naive dispersion highlights spurious background regions (middle); FedHetX isolates the injected 2× shift (right), p = 7.9 × 10⁻¹⁸.</em>
</p>

### Honest scope

Real data has no true τ² to measure, so we compare each estimator against three
reference targets across three federations — a full 3 × 3 grid, reported in the
supplement **including every cell we lose**. The summary:

- **Signal fraction** (what FedHetX estimates): FedHetX wins on Adult
  (0.77 vs 0.28) and Heart (0.52 vs 0.27), **loses on Bank** (0.20 vs 0.37).
- **Attribution magnitude**: naive dispersion wins all three — as it must, since
  it *is* a magnitude and the reference is that same statistic recomputed at
  higher budget.
- **Input-space heterogeneity** (aligned with neither): FedHetX leads on Adult
  (0.41 vs −0.27) and Bank (0.29 vs 0.12).

On the Bank loss: that audit ran at the paper's weakest replication budget,
`(R,B) = (3,6)`. We re-ran it at `(5,10)`
(`results/oracle_i2_bank_R5B10.json`). Tracking rises to **0.31** against
**0.39**, the across-seed sd falls from 0.29 to 0.17 and the negative seed
disappears — but the ordering does **not** reverse. Both budgets appear in the
supplement, not just the better one.

---

## Using the estimators on your own data

The statistical library is independent of the experiments and has no SHAP or
NumPy-2 constraint:

```python
import numpy as np
from fedhetx import compute_reml_i2, cochran_q

# Y: (K, d) mean point attributions per client
# V: (K, d) within-client variances from replication
Y = np.random.normal(0.5, 0.2, size=(10, 5))
V = np.random.uniform(0.01, 0.05, size=(10, 5))

for j in range(5):
    q_stat, p_val = cochran_q(Y[:, j], V[:, j])
    tau2, v_typ, i2 = compute_reml_i2(Y[:, j], V[:, j])
    print(f"feature {j}: Cochran Q p={p_val:.4f}  signal fraction I²={i2:.1%}")
```

---

## Repository layout

```text
├── fedhetx/          # estimators, experiment scripts, tooling, requirements
│   ├── estimators.py     # the statistical library (DL / PM / REML, Q, KH, Q-profile)
│   ├── ENVIRONMENT.md    # exact hardware, OS, pins, measured runtimes
│   └── README.md         # full per-experiment command reference
├── results/          # every experiment output as JSON  (all paper numbers)
├── figs/             # publication PDFs and web PNGs
├── dashboard/        # offline interactive companion — open dashboard/index.html
└── Makefile          # make reproduce / test / grid / figures
```

Checks used before submission:

```bash
make test     # python -m pytest -q                  estimator correctness
make audit    # python fedhetx/audit_tex.py          LaTeX labels, refs, captions
make refs     # python fedhetx/verify_refs.py        references.bib vs CrossRef/arXiv
make anon     # python fedhetx/make_anon_bundle.py   build + leak-check the blind zip
```

---

## License

MIT — see [`LICENSE`](LICENSE).
