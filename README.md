# FedHetX: Separating Signal from Noise in Federated Feature Attributions

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![Framework: NumPy | scikit-learn | SHAP](https://img.shields.io/badge/Framework-NumPy%20%7C%20scikit--learn%20%7C%20SHAP-orange.svg)](https://numpy.org/)
[![Conference: AAAI 2027](https://img.shields.io/badge/Conference-AAAI%202027-purple.svg)](https://aaai.org/)

Code and data for **"Federated Explanations Are a Meta-Analysis: Separating
Signal from Noise in Client Disagreement"** (AAAI-27, Main Technical Track).

Every number in the paper comes from a file in [`results/`](results/). Nothing is
hand-entered, and every script is explicitly seeded — re-running the synthetic
suite regenerates its output files byte-for-byte identically. (The one exception
is `server_ms_per_round` in `e8_cost.json`, which is a wall-clock measurement and
varies with machine load.) This README tells you how to check that, with or
without running anything.

---

## Start here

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
**loses** to the baseline — see *Honest scope* below. For panel mappings, data sources, and instructions on rebuilding the page, see the [dashboard guide](dashboard/README.md).

### 2. Check a specific number — no install

All experiment outputs are plain JSON in [`results/`](results/). For example,
the headline real-data claim (Adult, Spearman ρ = 0.62 vs 0.15, mean over 10 seeds):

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
resolves to this package. Real datasets (Adult, Bank, UCI Heart, MNIST) are automatically fetched by `scikit-learn`, OpenML, or `torchvision` during script execution — no manual dataset downloads or zip extractions are required.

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

The proofs and extra experiments are in [`supplementary.pdf`](supplementary.pdf).
The paper's LaTeX sources are not part of this repository.

---

## Which command produces which paper claim

| Paper artifact | Command | Output |
|---|---|---|
| **Table 1** — Q1 recovery (bias, RMSE, AUROC) | `python fedhetx/run_experiments.py` | `results/q1.json` |
| **Q2 text** — small-*K* boundary rates, KH coverage | `python fedhetx/run_experiments.py` | `results/q2.json` |
| **Figure 2** — (a) null calibration, (b) compute-matched AUROC | `python fedhetx/null_calibration.py`, `python fedhetx/revision_experiments.py`, then `python fedhetx/make_figures3.py` | `results/null_calibration.json`, `results/revision_experiments.json`, `figs/fig_revision.pdf` (in the paper as `fig_heterogeneity.pdf`) |
| **Table 2** — flag sets under both nulls | `python fedhetx/real_data_experiment.py`, `fedavg_experiment.py`, `real_data_general.py`, `femnist_experiment.py` | `results/adult_real.json`, `fedavg.json`, `real_*.json`, `mnist_fedavg_ig.json` |
| **Figure 3** — Adult signal fraction vs high-budget reference (10 seeds) | `python fedhetx/oracle_i2.py --seeds 10`, then `python fedhetx/make_fig_adult_corrected.py` | `results/oracle_i2_adult.json`, `figs/fig_adult.pdf` |
| **Supplement Table (cross-dataset grid)** | `make grid` | `results/oracle_i2_{adult,bank,heart}.json`, `adult_kruskal.json` |
| **Supplement §D** — Proposition 3 check | `python fedhetx/prop3_verify.py --reps 15000` | `results/prop3_verify.json` |
| Bank higher-budget re-run | `R=5 B=10 OUT=oracle_i2_bank_R5B10.json python fedhetx/bank_oracle_i2.py` | `results/oracle_i2_bank_R5B10.json` |
| MNIST vision audit | `python fedhetx/femnist_experiment.py` | `results/mnist_fedavg_ig.json` |
| Communication / runtime cost | `python fedhetx/deep_experiments.py` | `results/e8_cost.json` |
| Client wall-clock of the Adult audit | `python fedhetx/cost_timing.py --seeds 5` | `results/cost_timing.json` |
| Camera-ready checks (supplement §E, §G) | `python fedhetx/camera_ready_checks.py summary` after its `coupling`, `boot`, `fedavg` and `weighted` stages | `results/camera_ready_checks.json`, `results/fedavg_stability10.json`, `results/check_parts/` |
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

Each client transmits **3d + 1 floats** (φ̂ₖ, σ̂ₖ, ω̂ₖ, nₖ) with **zero extra
communication rounds** — 61 numbers for a 20-feature model, a 3.05× payload
overhead. The two variance components are sent *separately* because the
calibrated null needs the split, not only the sum. Server-side REML plus
$Q$-profile intervals over 20 features take 98 ms at *K* = 20, and the
2×10⁴-draw null bootstrap adds 47 ms per feature (`results/e8_cost.json`).

---

## Results

### Synthetic federations (ground truth known by construction)

| Estimator | Bias | AUROC |
|---|---|---|
| Naive dispersion | +0.152 | 0.651 |
| Federated-SHAP averaging (published aggregation rule) | +0.046 | 0.846 |
| Size regression | +0.024 | 0.742 |
| **FedHetX (REML)** | **+0.007** | **0.878** |
| Oracle (true vₖ) | +0.001 | 0.922 |

400 replications, *K* = 20, *d* = 20, typical within-client variance
v̄ = 0.154 — `results/q1.json`. Naive dispersion is unbiased for τ² + v̄, so its
bias *is* v̄; quoting a bias *ratio* against it says more about the noise level
than about the method, which is why we report absolute bias and v̄ instead.

**This table is not compute-matched.** The baselines see a 5-reseed mean while
FedHetX pays R + B = 25 explainer evaluations. Charged the same budget, the
published aggregation rule reaches AUROC 0.84–0.88 and **beats FedHetX below
about 15 evaluations per client** — see `results/revision_experiments.json`.

### Calibrated inference

Plugging *estimated* v̂ₖ into Cochran's *Q* invalidates its χ² reference: under a
true null at nominal 5% it rejects at 9–60%, worsening as *K* grows. A
Benjamini–Hochberg step cannot repair invalid marginals. FedHetX therefore
references *Q* against a parametric bootstrap that replays the replication
pipeline, bringing the size to 6–10%.

| reference | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|
| χ², (R,B)=(3,6) | 15.8% | 24.9% | 36.9% | 60.1% |
| **calibrated**, (R,B)=(3,6) | **6.4%** | **7.1%** | **6.8%** | **6.1%** |

1000 replications per cell — `results/null_calibration.json`. The calibrated test
is a large improvement, not an exact one, and it inherits the explainer-normality
assumption: under t₃ or lognormal level noise its size degrades to 18–24%.

### Real data

<p align="center">
  <img src="figs/fig_adult.png" width="850" alt="FedHetX on Adult Census Income"/>
  <br>
  <em>Adult Census, 10 occupational silos. Left: FedHetX signal fraction I² against a high-budget reference (mean Spearman 0.62 over 10 seeds). Right: normalized naive dispersion (0.15).</em>
</p>

<p align="center">
  <img src="figs/fig_mnist.png" width="820" alt="MNIST FedAvg Integrated Gradients audit"/>
  <br>
  <em>MNIST, FedAvg MLP (25 rounds, 0.927 accuracy), K=10 non-IID Dirichlet partitions, Integrated Gradients over 7×7 superpixels. Naive dispersion highlights spurious background regions (middle); FedHetX isolates the injected intensity shift (+0.45 on one 4×4 patch, right), calibrated p_adj = 0.006. Under the calibrated null the flagged set falls from 25 regions to 8, and to 5 with the magnitude gate at g = 0.05 — none of them negligible-magnitude, with the injected region retained.</em>
</p>

### Honest scope

Real data has no true τ² to measure, so we compare each estimator against three
reference targets across three federations — a full 3 × 3 grid, reported in the
supplement **including every cell we lose**. The summary:

- **Signal fraction** (what FedHetX estimates): FedHetX wins on Adult
  (0.62 vs 0.15 over 10 seeds) and Heart (0.52 vs 0.27), **loses on Bank** (0.20 vs 0.37 at
  the (3,6) budget; 0.31 vs 0.39 when re-run at (5,10)).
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
├── supplementary.pdf # proofs and extra experiments cited as "supplement" in the paper
├── dashboard/        # offline interactive companion — open dashboard/index.html
└── Makefile          # make reproduce / test / grid / figures
```

Correctness tests: `make test` (or `python -m pytest -q` from the repository root).

## Citation

```bibtex
@inproceedings{fedhetx2027,
  title     = {Federated Explanations Are a Meta-Analysis: Separating Signal from Noise in Client Disagreement},
  author    = {Ahmad, Adeel and Akarma, Ali and Arief, Mansur},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

## License

MIT — see [`LICENSE`](LICENSE).
