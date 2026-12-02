<div align="center">

# FedHetX: Separating Signal from Noise in Federated Feature Attributions

### *Federated Explanations Are a Meta-Analysis: Separating Signal from Noise in Client Disagreement*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg?style=flat-square)](fedhetx/ENVIRONMENT.md)
[![Stack: NumPy <2 | SHAP 0.44.0](https://img.shields.io/badge/Stack-NumPy%20%3C2%20%7C%20SHAP%200.44.0-orange.svg?style=flat-square)](fedhetx/requirements.txt)
[![Tests: 16 Passing](https://img.shields.io/badge/Pytest-16%20Passing-brightgreen.svg?style=flat-square)](#library-usage)
[![Venue: AAAI 2027](https://img.shields.io/badge/Conference-AAAI%202027-purple.svg?style=flat-square)](#citation)

**Adeel Ahmad · Ali Akarma · Mansur Arief**

[Overview](#overview) • [Quick Inspection](#quick-inspection) • [Installation](#installation) • [Reproduction](#reproduction) • [Results](#results) • [Estimator API](#library-usage) • [Layout](#repository-layout) • [Citation](#citation)

</div>

---

Official code, pre-computed experimental outputs, interactive companion dashboard, and [supplementary PDF](supplementary.pdf) for the AAAI-27 Main Technical Track paper **"Federated Explanations Are a Meta-Analysis: Separating Signal from Noise in Client Disagreement"**.

Every number reported in the paper is generated from a JSON artifact in [`results/`](results/). All scripts are explicitly seeded: re-running the synthetic suite reproduces its JSON outputs byte-for-byte (the sole exception is `server_ms_per_round` in [`results/e8_cost.json`](results/e8_cost.json), which is a wall-clock timing measurement).

> [!NOTE]
> Proofs and extended experiments referenced as *"supplement"* in the paper are in [`supplementary.pdf`](supplementary.pdf). The paper's LaTeX source files are maintained separately and are not part of this repository.

---

<a id="overview"></a>
## 🧭 Overview & Problem Formulation

When clients in a federated network compute local feature attributions for a shared model, those explanations disagree across clients. Existing aggregation pipelines either **average** the disagreement away (treating all variance as noise) or **report raw dispersion** across clients (treating all variance as genuine population heterogeneity).

<p align="center">
  <img src="figs/fig_nonident.png" width="750" alt="Unidentifiability of single-point explanations"/>
  <br>
  <em>Proposition 1. From one point attribution per client (left), true heterogeneity τ² cannot be separated from local sampling noise v<sub>k</sub> and explainer Monte-Carlo noise. Both readings are consistent with the same data. FedHetX restores identifiability with a lightweight local replication protocol (right).</em>
</p>

Observed client attributions decompose into three variance sources:

```math
\hat{\phi}_{k,j} = \theta_j + \eta_{k,j} + \varepsilon_{k,j} + \xi_{k,j}
```

| Term | Distribution / Meaning | Role in Decomposition |
|---|---|---|
| **$\theta_j$** | True consensus attribution for feature $j$ | Population-level feature importance |
| **$\eta_{k,j}$** | $\eta_{k,j} \sim \mathcal{N}(0, \tau_j^2)$ | **Genuine cross-client heterogeneity** (target signal) |
| **$\varepsilon_{k,j}$** | $\varepsilon_{k,j} \sim \mathcal{N}(0, v_{k,j})$ | Finite-sample noise from limited local client data |
| **$\xi_{k,j}$** | $\xi_{k,j} \sim \mathcal{N}(0, \sigma_{\text{alg}}^2)$ | Monte-Carlo variance from stochastic explainers (e.g., KernelSHAP) |

Because the server only observes the sum when clients report a single point estimate, $\tau_j^2$ is **unidentifiable**. FedHetX restores identifiability without extra communication rounds:

```mermaid
flowchart LR
    subgraph Client["Client k: Local Replication"]
        C1["R explainer reseeds"]
        C2["B local bootstraps"]
    end
    subgraph Server["Server: Meta-Analysis"]
        S1["REML tau2 and signal fraction I2"]
        S2["Calibrated Q test and BH flags"]
    end
    subgraph Artifacts["Reproducible Outputs"]
        O1["JSON outputs in results"]
        O2["Offline companion dashboard"]
    end
    C1 -->|"3d + 1 floats"| S1
    C2 -->|"variance split"| S1
    S1 --> S2
    S2 --> O1
    O1 --> O2
```

From the transmitted variance split $(\hat{\sigma}_k, \hat{\omega}_k)$, the server estimates $\hat{v}_k$, solves for $\tau_j^2$ via REML, and computes the signal fraction:

```math
I^2_j = \frac{\tau_j^2}{\tau_j^2 + v_{\text{typical}, j}}
```

- **Communication cost**: Each client sends **$3d + 1$ floats** $(\hat{\phi}_k, \hat{\sigma}_k, \hat{\omega}_k, n_k)$ in **zero extra rounds**—61 floats for a 20-feature model (`3.05x` payload over sending $\hat{\phi}_k$ alone). Sending the two variance components separately is required because the calibrated null test uses the split rather than only their sum.
- **Server compute**: REML plus $Q$-profile intervals over 20 features takes **98 ms** at $K = 20$; the $2 \times 10^4$-draw calibrated null bootstrap adds **47 ms** per feature ([`results/e8_cost.json`](results/e8_cost.json)).

---

<a id="quick-inspection"></a>
## ⚡ Quick Inspection (Zero Install)

Both inspection paths below require **no Python environment or dependencies**.

### 1. Interactive Offline Dashboard (~10 seconds)

Open [`dashboard/index.html`](dashboard/index.html) directly in any browser (double-click or drag into a tab). It is a single self-contained HTML file (~81 KB) with zero external network calls that walks through the paper's argument across eight panels drawn directly from [`results/`](results/)—including datasets and targets where FedHetX loses to naive dispersion. See [`dashboard/README.md`](dashboard/README.md) for panel mappings and rebuild instructions (`python build.py`).

### 2. Direct JSON Verification

Every paper statistic can be inspected directly from [`results/`](results/). For example, to check the headline Adult signal-fraction result (mean Spearman $\rho = 0.62$ vs. $0.15$ over 10 seeds):

```bash
python -c "import json; print(json.load(open('results/oracle_i2_adult.json'))['multiseed'])"
```

---

<a id="installation"></a>
## ⚙️ Installation & Environment Setup

All released JSON artifacts were generated on **CPU only** under **Python 3.11** with pinned dependencies in [`fedhetx/requirements.txt`](fedhetx/requirements.txt). Full hardware, OS, and timing details are documented in [`fedhetx/ENVIRONMENT.md`](fedhetx/ENVIRONMENT.md).

> [!IMPORTANT]
> **Two dependency pins and thread pinning are load-bearing for exact reproduction:**
> 1. **`numpy<2` (`numpy==1.26.4`) and `shap==0.44.0`**: SHAP `0.44.0` calls `np.obj2sctype` (removed in NumPy 2.0), and SHAP `0.5x` changed `KernelExplainer` internals. Install into a clean virtual environment rather than a global Python with NumPy 2.x.
> 2. **Pin threads (`OMP_NUM_THREADS=1`)**: `femnist_experiment.py` uses float32 BLAS reductions whose rounding order depends on OpenMP thread count; multi-threaded runs shift per-region $\hat{I}^2$ by up to `0.055`. Pinning threads also prevents 5 concurrent `joblib` workers from oversubscribing 6-core CPUs.

<details open>
<summary><b>Linux / macOS (bash / zsh)</b></summary>

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r fedhetx/requirements.txt

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

</details>

<details>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r fedhetx/requirements.txt

$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

</details>

### Verify Environment Before Reproducing

Run all commands **from the repository root** so `from fedhetx import ...` resolves via the root package (or `conftest.py` for `pytest`):

```bash
python -m pytest -q
```

Expected output: `16 passed` (~2–3 seconds covering 11 estimator tests and 5 calibration tests).

> [!TIP]
> To confirm your installed numerical stack matches the reference environment before launching long KernelSHAP runs, check `acc` in [`results/oracle_i2_bank.json`](results/oracle_i2_bank.json): the deterministic Bank classifier (`random_state=0`) must report `acc = 0.911538` across every seed (see [`fedhetx/ENVIRONMENT.md`](fedhetx/ENVIRONMENT.md)).

Real datasets are fetched automatically on first run (internet connection required): **Adult**, **Bank Marketing**, **German Credit**, and **MNIST** via `scikit-learn`'s `fetch_openml`, and **UCI Heart Disease** via `urllib.request`.

---

<a id="reproduction"></a>
## 🔬 Reproducing Paper Results

Measured runtimes on the reference CPU (AMD Ryzen 5 5600H, 6 cores, CPU only) from [`fedhetx/ENVIRONMENT.md`](fedhetx/ENVIRONMENT.md) and [`Makefile`](Makefile):

| Stage | `make` Target | Approximate Time | Scope |
|---|---|---|---|
| Unit tests | `make test` | ~2 s | 11 estimator + 5 calibration tests |
| Synthetic suite | `make synthetic` | ~3 min | `run_experiments`, `deep_experiments`, `prop3_verify`, `revision_experiments`, `counterexample` |
| Null calibration | `make calib` | ~1–2 min | `null_calibration.py` |
| Real-data audits | `make real` | ~45 min | Adult, Bank, Heart, German Credit, FedAvg, MNIST, sweeps, timing |
| Cross-dataset grid | `make grid` | ~55 min | Adult/Bank/Heart signal-fraction oracle grids + Adult Kruskal |
| Figures | `make figures` | ~35 s | Regenerates all PDF and PNG figures in [`figs/`](figs/) |
| **Full pipeline** | **`make reproduce`** | **~2 h** | Runs all stages above sequentially |

Run the entire pipeline with GNU `make`:

```bash
make reproduce
```

> [!WARNING]
> If regenerating figures manually without `make`, run `python fedhetx/make_fig_adult_corrected.py` **after** `python fedhetx/make_figures.py`, because `make_figures.py` writes a different plot to `figs/fig_adult.pdf`.

<details>
<summary><b>Manual execution without <code>make</code> (equivalent to <code>Makefile</code> stages)</b></summary>

```bash
# 1. Unit tests
python -m pytest -q fedhetx/test_estimators.py fedhetx/test_calibration.py

# 2. Synthetic & calibration suites
python fedhetx/run_experiments.py
python fedhetx/deep_experiments.py
python fedhetx/prop3_verify.py --reps 15000
python fedhetx/revision_experiments.py
python fedhetx/counterexample.py
python fedhetx/null_calibration.py

# 3. Real-data audits
python fedhetx/real_data_experiment.py
python fedhetx/adult_natural.py
python fedhetx/bank_experiment.py
python fedhetx/heart_experiment.py
python fedhetx/fedavg_experiment.py
python fedhetx/femnist_experiment.py
python fedhetx/real_data_general.py
python fedhetx/stability_sweep.py
python fedhetx/effect_size_adult.py
python fedhetx/cost_timing.py --seeds 5

# 4. Cross-dataset grid (supplement Table 1)
python fedhetx/oracle_i2.py --seeds 10
python fedhetx/adult_kruskal.py
python fedhetx/bank_oracle_i2.py
python fedhetx/heart_oracle_i2.py

# 5. Figures (run make_fig_adult_corrected.py last)
python fedhetx/make_figures.py
python fedhetx/make_figures2.py
python fedhetx/make_figures3.py
python fedhetx/make_fig_mnist.py
python fedhetx/make_fig_adult_corrected.py
```

</details>

### Claim → Command → Artifact Mapping

| Paper Artifact | Command (from repo root) | Output File(s) |
|---|---|---|
| **Table 1** — Q1 recovery (bias, RMSE, AUROC) | `python fedhetx/run_experiments.py` | [`results/q1.json`](results/q1.json) |
| **Q2 text** — small-$K$ boundary rates, KH coverage | `python fedhetx/run_experiments.py` | [`results/q2.json`](results/q2.json) |
| **Figure 2** — (a) null calibration, (b) compute-matched AUROC | `python fedhetx/null_calibration.py`, `python fedhetx/revision_experiments.py`, `python fedhetx/make_figures3.py` | [`results/null_calibration.json`](results/null_calibration.json), [`results/revision_experiments.json`](results/revision_experiments.json), [`figs/fig_revision.pdf`](figs/fig_revision.pdf) |
| **Table 2** — flag sets under both nulls | `python fedhetx/real_data_experiment.py`, `fedavg_experiment.py`, `real_data_general.py`, `femnist_experiment.py` | [`results/adult_real.json`](results/adult_real.json), [`results/fedavg.json`](results/fedavg.json), `results/real_*.json`, [`results/mnist_fedavg_ig.json`](results/mnist_fedavg_ig.json) |
| **Figure 3** — Adult signal fraction vs. reference (10 seeds) | `python fedhetx/oracle_i2.py --seeds 10`, `python fedhetx/make_fig_adult_corrected.py` | [`results/oracle_i2_adult.json`](results/oracle_i2_adult.json), [`figs/fig_adult.pdf`](figs/fig_adult.pdf) |
| **Supplement Table** — cross-dataset grid | `make grid` (or individual grid scripts) | [`results/oracle_i2_adult.json`](results/oracle_i2_adult.json), [`results/oracle_i2_bank.json`](results/oracle_i2_bank.json), [`results/oracle_i2_heart.json`](results/oracle_i2_heart.json), [`results/adult_kruskal.json`](results/adult_kruskal.json) |
| **Supplement §D** — Proposition 3 rate check | `python fedhetx/prop3_verify.py --reps 15000` | [`results/prop3_verify.json`](results/prop3_verify.json) |
| **Bank $(5,10)$ re-run** | `R=5 B=10 OUT=oracle_i2_bank_R5B10.json python fedhetx/bank_oracle_i2.py` *(PowerShell: set `$env:R=5; $env:B=10; $env:OUT='oracle_i2_bank_R5B10.json'`)* | [`results/oracle_i2_bank_R5B10.json`](results/oracle_i2_bank_R5B10.json) |
| **MNIST vision audit** | `python fedhetx/femnist_experiment.py` | [`results/mnist_fedavg_ig.json`](results/mnist_fedavg_ig.json) |
| **Communication / server runtime** | `python fedhetx/deep_experiments.py` | [`results/e8_cost.json`](results/e8_cost.json) |
| **Client wall-clock (Adult)** | `python fedhetx/cost_timing.py --seeds 5` | [`results/cost_timing.json`](results/cost_timing.json) |
| **Camera-ready checks (Supplement §E, §G)** | `python fedhetx/camera_ready_checks.py summary` after `coupling`, `boot`, `fedavg`, and `weighted` stages | [`results/camera_ready_checks.json`](results/camera_ready_checks.json), [`results/fedavg_stability10.json`](results/fedavg_stability10.json), [`results/check_parts/`](results/check_parts/) |
| **Coalition-budget sensitivity** | `python fedhetx/remaining_experiments.py m` | [`results/capgain_matched.json`](results/capgain_matched.json), [`results/m_sweep.json`](results/m_sweep.json) |

A complete per-script reference—including supplementary robustness, misspecification, Bayesian comparator, and TeX/citation audit scripts—is in [`fedhetx/README.md`](fedhetx/README.md).

---

<a id="results"></a>
## 📊 Main Findings & Honest Scope

### Synthetic Federations (Ground Truth Known by Construction)

400 replications, $K = 20$, $d = 20$, typical within-client variance $\bar{v} = 0.154$ ([`results/q1.json`](results/q1.json)):

| Estimator | Bias | AUROC |
|---|---|---|
| Naive dispersion | +0.152 | 0.651 |
| Federated-SHAP averaging (published aggregation rule) | +0.046 | 0.846 |
| Size regression | +0.024 | 0.742 |
| **FedHetX (REML)** | **+0.007** | **0.878** |
| Oracle (true $v_k$) | +0.001 | 0.922 |

Naive dispersion is unbiased for $\tau^2 + \bar{v}$, so its bias equals $\bar{v}$; reporting absolute bias alongside $\bar{v}$ avoids noise-dependent bias ratios.

> [!NOTE]
> **Compute-matching boundary:** The table above is not compute-matched—baselines use a 5-reseed mean while FedHetX uses $R + B = 25$ explainer evaluations. When charged the same evaluation budget, the published aggregation rule reaches AUROC `0.84–0.88` and **beats FedHetX below roughly 15 evaluations per client** ([`results/revision_experiments.json`](results/revision_experiments.json)).

### Calibrated Inference

Plugging estimated $\hat{v}_k$ into Cochran's $Q$ invalidates its asymptotic $\chi^2$ reference: under a true null at nominal $\alpha = 5\%$, $\chi^2$ rejects at `9–60%` as $K$ grows, and Benjamini–Hochberg cannot repair invalid marginal $p$-values. FedHetX references $Q$ against a parametric bootstrap replaying the replication pipeline (1,000 replications per cell, [`results/null_calibration.json`](results/null_calibration.json)):

| Reference | $K = 5$ | $K = 10$ | $K = 20$ | $K = 50$ |
|---|---|---|---|---|
| $\chi^2$, $(R,B) = (3,6)$ | 15.8% | 24.9% | 36.9% | 60.1% |
| **Calibrated**, $(R,B) = (3,6)$ | **6.4%** | **7.1%** | **6.8%** | **6.1%** |

The calibrated test substantially improves size control, though it is not exact and inherits explainer-normality assumptions: under $t_3$ or lognormal level noise, realized size degrades to `18–24%`.

### Real-Data Audits

<p align="center">
  <img src="figs/fig_adult.png" width="850" alt="FedHetX on Adult Census Income"/>
  <br>
  <em>Adult Census, 10 occupational silos. Left: FedHetX signal fraction I² against a high-budget reference (mean Spearman 0.62 over 10 seeds). Right: normalized naive dispersion (0.15).</em>
</p>

<p align="center">
  <img src="figs/fig_mnist.png" width="820" alt="MNIST FedAvg Integrated Gradients audit"/>
  <br>
  <em>MNIST, FedAvg MLP (25 rounds, 0.927 accuracy), K=10 non-IID Dirichlet partitions, Integrated Gradients over 7×7 superpixels. Naive dispersion highlights spurious background regions (middle); FedHetX isolates the injected intensity shift (+0.45 on one 4×4 patch, right), calibrated p<sub>adj</sub> = 0.006. Under the calibrated null the flagged set falls from 25 regions to 8, and to 5 with the magnitude gate at g = 0.05—retaining the injected region while dropping negligible-magnitude flags.</em>
</p>

### Honest Scope (Cross-Dataset Reference Grid)

Real datasets lack ground-truth $\tau^2$, so estimators are evaluated against three reference targets across three federations (full $3 \times 3$ grid in [`supplementary.pdf`](supplementary.pdf), **including every cell where FedHetX loses**):

- **Signal fraction** *(FedHetX's target)*: FedHetX leads on **Adult** (`0.62` vs. `0.15`, 10 seeds) and **Heart** (`0.52` vs. `0.27`), and **loses on Bank** (`0.20` vs. `0.37` at `(3,6)`; `0.31` vs. `0.39` at `(5,10)`).
- **Attribution magnitude**: Naive dispersion wins all three datasets, as expected since the reference target is raw attribution magnitude recomputed at higher budget.
- **Input-space heterogeneity** *(aligned with neither estimator)*: FedHetX leads on **Adult** (`0.41` vs. `-0.27`) and **Bank** (`0.29` vs. `0.12`).

On the Bank loss: the default audit ran at the weakest replication budget `(R,B) = (3,6)`. Re-running at `(5,10)` ([`results/oracle_i2_bank_R5B10.json`](results/oracle_i2_bank_R5B10.json)) improves Spearman tracking from `0.20` to **0.31** (vs. **0.39** for naive dispersion), cuts across-seed SD from `0.29` to `0.17`, and eliminates the negative seed, but does **not** reverse the ranking. Both budgets are reported in the supplement.

---

<a id="library-usage"></a>
## 📦 Standalone Estimator Library

The core meta-analysis estimators ([`fedhetx/estimators.py`](fedhetx/estimators.py)) and calibrated null routines ([`fedhetx/calibration.py`](fedhetx/calibration.py)) are decoupled from the experiment scripts and have **no `shap` or `numpy<2` restriction** (they run on NumPy $\ge 1.24$).

Exported top-level helpers in [`fedhetx/__init__.py`](fedhetx/__init__.py) include `compute_reml_i2`, `cochran_q`, `dl_tau2`, `pm_tau2`, `reml_tau2`, `pooled_mean`, `knapp_hartung_ci`, `wald_mu_ci`, `qprofile_tau2_ci`, and `reml_profile_tau2_ci`.

```python
import numpy as np
from fedhetx import compute_reml_i2, cochran_q

# Y: (K, d) mean point attributions per client
# V: (K, d) within-client variances from local replication
rng = np.random.default_rng(0)
Y = rng.normal(0.5, 0.2, size=(10, 5))
V = rng.uniform(0.01, 0.05, size=(10, 5))

for j in range(5):
    q_stat, p_val = cochran_q(Y[:, j], V[:, j])
    tau2, v_typ, i2 = compute_reml_i2(Y[:, j], V[:, j])
    print(f"feature {j}: Q={q_stat:.2f} (p={p_val:.4f})  I^2={i2:.1%}")
```

### Running Tests

Both test suites run from the repository root (enabled by [`conftest.py`](conftest.py)):

```bash
make test
# or directly:
python -m pytest -q fedhetx/test_estimators.py fedhetx/test_calibration.py
```

`fedhetx/test_estimators.py` checks 11 analytical/invariant properties (Cochran's $Q$, DerSimonian–Laird, Paule–Mandel, monotonicity, zero-truncation, REML boundary slope, interval bracketing, input validation), and `fedhetx/test_calibration.py` checks 5 properties of the calibrated null and Benjamini–Hochberg procedure (`16 passed` total).

---

<a id="repository-layout"></a>
## 🗂️ Repository Layout

```text
.
├── fedhetx/                # Estimators, experiment pipelines, figure builders, tests
│   ├── __init__.py         # Package exports (REML, DL, PM, Cochran's Q, CIs)
│   ├── estimators.py       # Statistical meta-analysis library
│   ├── calibration.py      # Parametric-bootstrap null for Q + Benjamini-Hochberg
│   ├── requirements.txt    # Pinned reproduction environment (numpy==1.26.4, shap==0.44.0)
│   ├── ENVIRONMENT.md      # Reference hardware, OS, determinism & thread-pinning notes
│   └── README.md           # Full script-by-script reproduction reference
├── results/                # Pre-computed JSON outputs backing all paper & supplement claims
├── figs/                   # Publication PDFs and web PNGs
├── dashboard/              # Self-contained offline companion (index.html, build.py, template.html)
├── supplementary.pdf       # Camera-ready proofs and extended experiments
├── conftest.py             # Adds fedhetx/ to sys.path for root-level pytest runs
├── Makefile                # Reproduction targets (test, synthetic, calib, real, grid, figures)
└── LICENSE                 # MIT License
```

---

<a id="citation"></a>
## 📝 Citation & License

If you use this code or data in your research, please cite:

```bibtex
@inproceedings{fedhetx2027,
  title     = {Federated Explanations Are a Meta-Analysis: Separating Signal from Noise in Client Disagreement},
  author    = {Ahmad, Adeel and Akarma, Ali and Arief, Mansur},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Released under the **MIT License** — see [`LICENSE`](LICENSE).
