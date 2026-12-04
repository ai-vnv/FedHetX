<div align="center">

<img src="docs/assets/hero-banner.svg" alt="FedHetX: Separating Signal from Noise in Federated Feature Attributions" width="100%" />

<br />

[![Venue: AAAI 2027](https://img.shields.io/badge/AAAI_2027-Main_Technical_Track-6366F1?style=for-the-badge)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](fedhetx/ENVIRONMENT.md)
[![Tests: 16 Passing](https://img.shields.io/badge/Pytest-16_Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](#library-usage)
[![Dashboard: Offline](https://img.shields.io/badge/Dashboard-~81_KB_Offline-22D3EE?style=for-the-badge&logo=html5&logoColor=white)](#quick-inspection)
[![النسخة العربية](docs/assets/btn-arabic.svg)](README.ar.md)

<br />

🌐 **Language / اللغة:** **English** • [**العربية**](README.ar.md)

<br />

**Tech Stack**

![Python 3.11](https://img.shields.io/badge/Python-3.11.9-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26.4_(%3C2)-013243?style=flat-square&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.11.4-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.1.4-150458?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8.4-11557C?style=flat-square)
![SHAP](https://img.shields.io/badge/SHAP-0.44.0-FF4B4B?style=flat-square)
![joblib](https://img.shields.io/badge/joblib-1.4.2-4B5563?style=flat-square)

<br />

[🧭 Overview](#overview) • [🏗️ Protocol](#architecture) • [⚡ Quick Inspection](#quick-inspection) • [⚙️ Setup](#installation) • [🔬 Reproduction](#reproduction) • [📊 Findings](#results) • [📦 Library API](#library-usage) • [⚠️ Limitations](#limitations) • [🗂️ Layout](#repository-layout) • [📝 Citation](#citation)

</div>

<details>
<summary><b>📑 Full Table of Contents</b></summary>

1. [🧭 Overview & Problem Formulation](#overview)
2. [🏗️ Protocol & Architecture](#architecture)
3. [⚡ Quick Inspection (Zero Install)](#quick-inspection)
4. [⚙️ Installation & Environment Setup](#installation)
5. [🔬 Reproducing Paper Results](#reproduction)
6. [📊 Main Findings & Honest Scope](#results)
7. [📦 Standalone Estimator Library & Testing](#library-usage)
8. [⚠️ Limitations & Troubleshooting](#limitations)
9. [🗂️ Repository Layout](#repository-layout)
10. [📝 Citation, Contributing & License](#citation)

</details>

<br />

Official code, pre-computed experimental outputs, interactive offline companion dashboard, and [`supplementary.pdf`](supplementary.pdf) for the **AAAI-27 Main Technical Track** paper **"Federated Explanations Are a Meta-Analysis: Separating Signal from Noise in Client Disagreement"** *(Adeel Ahmad · Ali Akarma · Mansur Arief)*.

Every numerical claim in the paper is generated directly from a JSON artifact in [`results/`](results/). All experiment entry points set explicit seeds: re-running the synthetic suite reproduces its JSON outputs byte-for-byte (with the sole exception of wall-clock timing `server_ms_per_round` in [`results/e8_cost.json`](results/e8_cost.json)).

> [!NOTE]
> Proofs and extended experiments referenced as *"supplement"* in the paper reside in [`supplementary.pdf`](supplementary.pdf). The paper's LaTeX manuscript sources are maintained separately and are not part of this release.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="overview"></a>
## 🧭 Overview & Problem Formulation

When federated clients compute local feature attributions for a shared model, client explanations naturally disagree. Existing aggregation pipelines either **average disagreement away** (treating all variance as nuisance noise) or **report raw cross-client dispersion** (treating all variance as genuine population heterogeneity).

<div align="center">
  <img src="figs/fig_nonident.png" width="760" alt="Non-identifiability of single-point federated attributions" />
  <br />
  <sub><em><b>Proposition 1</b> (<a href="results/e4_nonident.json"><code>results/e4_nonident.json</code></a>). From a single point attribution per client, the implied between-client variance &tau;&sup2; traces an unidentifiable linear trade-off as the assumed within-client variance v<sub>0</sub> varies (grey line). Local replication in FedHetX estimates v&#770; = 0.0350 (dashed blue line), pinpointing the true heterogeneity &tau;&sup2; = 0.05 (green diamond).</em></sub>
</div>

<br />

Observed local attributions decompose into four distinct components:

```math
\hat{\phi}_{k,j} = \theta_j + \eta_{k,j} + \varepsilon_{k,j} + \xi_{k,j}
```

| Term | Distribution / Form | Role in Attribution Decomposition |
|---|---|---|
| **$\theta_j$** | Population consensus mean for feature $j$ | Baseline global feature importance |
| **$\eta_{k,j}$** | $\eta_{k,j} \sim \mathcal{N}(0, \tau_j^2)$ | **Genuine cross-client heterogeneity** (target signal) |
| **$\varepsilon_{k,j}$** | $\varepsilon_{k,j} \sim \mathcal{N}(0, v_{k,j})$ | Finite-sample noise from limited local client dataset $D_k$ |
| **$\xi_{k,j}$** | $\xi_{k,j} \sim \mathcal{N}(0, \sigma_{\text{alg}}^2)$ | Monte-Carlo variance from stochastic explainers (e.g., KernelSHAP) |

### Method Capabilities vs. Existing Practice

| Approach | Separates $\tau_j^2$ from $v_k + \sigma_{\text{alg}}^2$? | Calibrated Null Inference | Extra Comm. Rounds | Synthetic Q1 Bias / AUROC (`results/q1.json`) |
|---|---|---|---|---|
| **Naive dispersion** | ![No](https://img.shields.io/badge/Split-No-F43F5E?style=flat-square) Unbiased for $\tau^2 + \bar{v}$ | ![None](https://img.shields.io/badge/Null-None-64748B?style=flat-square) | `0` | `+0.152` / `0.651` |
| **Federated-SHAP averaging** | ![Partial](https://img.shields.io/badge/Split-Partial-F59E0B?style=flat-square) Sample-size weighted only | ![None](https://img.shields.io/badge/Null-None-64748B?style=flat-square) | `0` | `+0.046` / `0.846` |
| **Size regression** | ![Partial](https://img.shields.io/badge/Split-Partial-F59E0B?style=flat-square) Ignores explainer variance | ![None](https://img.shields.io/badge/Null-None-64748B?style=flat-square) | `0` | `+0.024` / `0.742` |
| **FedHetX (REML + Calib. Null)** | ![Yes](https://img.shields.io/badge/Split-Yes-10B981?style=flat-square) Identifies $\hat{\sigma}_k, \hat{\omega}_k, \hat{\tau}_j^2$ | ![Bootstrap](https://img.shields.io/badge/Null-20k_Bootstrap-10B981?style=flat-square) | `0` | **`+0.007` / `0.878`** |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="architecture"></a>
## 🏗️ Protocol & Architecture

<div align="center">
  <img src="docs/assets/fedhetx-pipeline.gif" alt="FedHetX Variance-Split Protocol and Meta-Analysis Pipeline" width="100%" />
</div>

<details>
<summary><b>🔎 Inspectable Protocol Flowchart (Mermaid)</b></summary>

```mermaid
flowchart LR
    subgraph Client["Client k: Local Replication"]
        C1["R explainer reseeds -> omega_k"]
        C2["B local bootstraps -> sigma_k"]
    end
    subgraph Uplink["Single-Round Uplink"]
        U1["3d + 1 floats: (phi_k, sigma_k, omega_k, n_k)"]
    end
    subgraph Server["Server: Meta-Analysis & Null Calibration"]
        S1["v_k = sigma_k + omega_k / R -> REML tau2 and I2"]
        S2["20k Parametric Bootstrap Q* and BH flags"]
    end
    subgraph Artifacts["Reproducible Outputs"]
        O1["results/*.json"]
        O2["figs/*.pdf and dashboard/index.html"]
    end
    C1 --> U1
    C2 --> U1
    U1 --> S1
    S1 --> S2
    S2 --> O1
    O1 --> O2
```

</details>

### How Zero-Round Identifiability Works

1. **Client-side local replication ([`fedhetx/run_experiments.py`](fedhetx/run_experiments.py)):** On frozen local data $D_k$ of size $n_k$, client $k$ runs **$R$ explainer reseeds** to estimate explainer Monte-Carlo variance $\hat{\omega}_k$ and mean attribution $\hat{\phi}_k$, plus **$B$ bootstrap resamples** of $D_k$ (total local variance $\hat{u}_k$) to isolate finite-sample variance $\hat{\sigma}_k = \max(\hat{u}_k - \hat{\omega}_k, 0)$.
2. **Single-round variance-split uplink (`3d + 1` floats):** Instead of sending only $d$ attribution coordinates, client $k$ transmits $(\hat{\phi}_k, \hat{\sigma}_k, \hat{\omega}_k, n_k)$ in **zero extra communication rounds**—`61` floats for a 20-feature model (`3.05x` over `20`, vs. `41` floats if only the variance sum were sent). Sending the split is mandatory because calibrated null testing replays the separate $(R, B)$ sampling laws ([`fedhetx/calibration.py`](fedhetx/calibration.py)).
3. **Server REML & calibrated inference ([`fedhetx/estimators.py`](fedhetx/estimators.py), [`fedhetx/calibration.py`](fedhetx/calibration.py)):** The server reconstructs $\hat{v}_k = \hat{\sigma}_k + \hat{\omega}_k / R$, solves for $\hat{\tau}_j^2$ via REML, and computes the signal fraction:

```math
I^2_j = \frac{\tau_j^2}{\tau_j^2 + v_{\text{typical}, j}}
```

- **Server compute ([`results/e8_cost.json`](results/e8_cost.json)):** At $K = 20, d = 20$, REML point estimation plus $Q$-profile confidence intervals takes **`98.49 ms` per round**; running $2 \times 10^4$ calibrated-null bootstrap draws adds **`47.03 ms` per feature**.
- **Client wall-clock ([`results/cost_timing.json`](results/cost_timing.json)):** Full single-process serial execution of the $K=10$ Adult KernelSHAP audit takes **`114.9 s` mean** at $(R,B)=(3,6)$ and **`176.2 s` mean** at $(R,B)=(5,10)$.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="quick-inspection"></a>
## ⚡ Quick Inspection (Zero Install)

Both verification paths below require **no Python packages or virtual environment**.

### 1. Interactive Offline Companion Dashboard

Open [`dashboard/index.html`](dashboard/index.html) directly in any browser (double-click or open via `file://`). It is a self-contained single HTML file (`83,005` bytes / `~81 KB`) with **zero external network calls** and a built-in light/dark theme toggle.

| Station | Interactive Content | Backing Artifact(s) |
|---|---|---|
| **00 · Thesis** | Headline KPIs & variance decomposition strip | `q1.json`, `oracle_i2_adult.json`, `e8_cost.json` |
| **01 · Non-identifiability** | Interactive $v_0$ slider illustrating Proposition 1 | Analytic model (`e4_nonident.json`) |
| **02 · Protocol & Cost** | Payload (`3d + 1`) and server timing breakdown | `e8_cost.json` |
| **03 · Synthetic Recovery** | Sortable Q1 bias, RMSE, AUROC & Bayesian comparator | `q1.json`, `q1_bayes.json` |
| **04 · Small-$K$ Coverage** | Boundary truncation & Knapp–Hartung vs. Wald CI coverage | `q2.json` |
| **05 · Replication Budget** | $\min(R, B)$ convergence frontier | `rb.json` |
| **06 · Real Data & Scope** | Adult scatter, forest plot & full $3 \times 3$ honest-scope selector | `oracle_i2_*.json`, `adult_*.json`, `bank.json`, `heart_natural.json` |
| **07 · Vision Audit** | $7 \times 7$ MNIST grid with magnitude gate inspector | `mnist_fedavg_ig.json` |

To rebuild [`dashboard/index.html`](dashboard/index.html) after re-running experiments (uses Python 3 standard library only; see [`dashboard/README.md`](dashboard/README.md)):

```bash
cd dashboard
python build.py
```

### 2. Direct JSON Verification

Inspect any paper statistic directly from [`results/`](results/). For example, to verify the 10-seed Adult signal-fraction Spearman correlation ($\rho = 0.621$ vs. $0.152$):

```bash
python -c "import json; print(json.load(open('results/oracle_i2_adult.json'))['multiseed'])"
```

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="installation"></a>
## ⚙️ Installation & Environment Setup

All released JSON outputs were produced on **CPU only** under **Python 3.11.9** with pinned versions in [`fedhetx/requirements.txt`](fedhetx/requirements.txt). Complete hardware, OS, and timing logs live in [`fedhetx/ENVIRONMENT.md`](fedhetx/ENVIRONMENT.md).

> [!IMPORTANT]
> **Two package pins and OpenMP thread pinning are load-bearing for exact reproduction:**
> 1. **`numpy==1.26.4` (`<2`) and `shap==0.44.0`:** SHAP `0.44.0` calls `np.obj2sctype` (removed in NumPy 2.0), causing `AttributeError` on NumPy 2.x; SHAP `0.5x` also changed `KernelExplainer` internals. Always install into a fresh virtual environment.
> 2. **Pin BLAS/OpenMP threads (`OMP_NUM_THREADS=1`):** `fedhetx/femnist_experiment.py` executes float32 BLAS reductions whose rounding order depends on thread count; unpinned runs shift per-region $\hat{I}^2$ by up to `0.055`. Pinning also prevents 5 concurrent `joblib` workers from oversubscribing 6-core CPUs.

<details open>
<summary><b>🐧 Linux / macOS (bash / zsh)</b></summary>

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
<summary><b>🪟 Windows (PowerShell)</b></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r fedhetx/requirements.txt

$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

</details>

### Pre-Flight Verification

Run all commands **from the repository root** so `from fedhetx import ...` and root [`conftest.py`](conftest.py) resolve cleanly:

```bash
python -m pytest -q
```

Expected output: `16 passed` (11 estimator tests + 5 calibration tests).

> [!TIP]
> Before launching long KernelSHAP runs, confirm your numerical stack matches the reference environment: [`results/oracle_i2_bank.json`](results/oracle_i2_bank.json) records `acc = 0.9115375197560269` (`0.911538`) for the deterministic Bank classifier (`random_state=0`) across all seeds (see [`fedhetx/ENVIRONMENT.md`](fedhetx/ENVIRONMENT.md)).

Real-data scripts automatically fetch public datasets on first execution (internet connection required): **Adult** (`adult` v2), **Bank Marketing** (`bank-marketing` v1), **German Credit** (`credit-g` v1), and **MNIST** (`mnist_784` v1) via `scikit-learn`'s `fetch_openml`, plus **UCI Heart Disease** (4 sites) via `urllib.request`.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="reproduction"></a>
## 🔬 Reproducing Paper Results

Reference runtimes measured on CPU only (AMD Ryzen 5 5600H, 6 cores / 12 threads, Windows 11 Pro) as defined in [`Makefile`](Makefile) and [`fedhetx/ENVIRONMENT.md`](fedhetx/ENVIRONMENT.md):

| Stage | `make` Target | Scripts Executed (per `Makefile`) | Reference Runtime |
|---|---|---|---|
| Unit tests | `make test` | `pytest -q fedhetx/test_estimators.py fedhetx/test_calibration.py` | ~2–7 s |
| Synthetic suite | `make synthetic` | `run_experiments`, `deep_experiments`, `prop3_verify --reps 15000`, `revision_experiments`, `counterexample` | ~7 min (`revision_experiments`: 244.8 s) |
| Null calibration | `make calib` | `null_calibration.py` | ~2.8 min (`167.2 s` recorded) |
| Real-data audits | `make real` | `real_data_experiment`, `adult_natural`, `bank_experiment`, `heart_experiment`, `fedavg_experiment`, `femnist_experiment`, `real_data_general`, `stability_sweep`, `effect_size_adult`, `cost_timing` | ~45 min |
| Cross-dataset grid | `make grid` | `oracle_i2 --seeds 10`, `adult_kruskal`, `bank_oracle_i2`, `heart_oracle_i2` | ~55 min |
| Figures | `make figures` | `make_figures`, `make_figures2`, `make_figures3`, `make_fig_mnist`, `make_fig_adult_corrected` | ~35 s |
| **Full pipeline** | **`make reproduce`** | Runs `test synthetic calib real grid figures` sequentially | **~2 h** |

With GNU `make` and pinned threads:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 make reproduce
```

> [!WARNING]
> **Figure build order:** If regenerating figures manually without `make`, run `python fedhetx/make_fig_adult_corrected.py` **after** `python fedhetx/make_figures.py`, because `make_figures.py` writes an earlier plot to `figs/fig_adult.pdf`. On **Windows** without GNU `make`, execute the manual command list below in PowerShell.

<details>
<summary><b>🖥️ Manual Execution Sequence (No <code>make</code> Required)</b></summary>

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

# 4. Cross-dataset oracle grid (Supplement Table 1)
python fedhetx/oracle_i2.py --seeds 10
python fedhetx/adult_kruskal.py
python fedhetx/bank_oracle_i2.py
python fedhetx/heart_oracle_i2.py

# 5. Publication PDF figures (always run make_fig_adult_corrected.py last)
python fedhetx/make_figures.py
python fedhetx/make_figures2.py
python fedhetx/make_figures3.py
python fedhetx/make_fig_mnist.py
python fedhetx/make_fig_adult_corrected.py
```

</details>

### Claim → Command → Artifact Traceability

| Paper Artifact | Command (from repo root) | Output File(s) |
|---|---|---|
| **Table 1** — Q1 recovery (bias, RMSE, AUROC) | `python fedhetx/run_experiments.py` | [`results/q1.json`](results/q1.json) |
| **Q1 Bayesian comparator** | `python fedhetx/bayes_comparator.py` | [`results/q1_bayes.json`](results/q1_bayes.json) |
| **Q2 text** — small-$K$ boundary rates & KH coverage | `python fedhetx/run_experiments.py` | [`results/q2.json`](results/q2.json) |
| **Figure 2** — (a) null calibration, (b) compute-matched AUROC | `python fedhetx/null_calibration.py`, `revision_experiments.py`, `make_figures3.py` | [`results/null_calibration.json`](results/null_calibration.json), [`results/revision_experiments.json`](results/revision_experiments.json), [`figs/fig_revision.pdf`](figs/fig_revision.pdf) |
| **Table 2** — flag sets under both nulls | `python fedhetx/real_data_experiment.py`, `fedavg_experiment.py`, `real_data_general.py`, `femnist_experiment.py` | [`results/adult_real.json`](results/adult_real.json), [`results/fedavg.json`](results/fedavg.json), `results/real_*.json`, [`results/mnist_fedavg_ig.json`](results/mnist_fedavg_ig.json) |
| **Figure 3** — Adult signal fraction vs. reference (10 seeds) | `python fedhetx/oracle_i2.py --seeds 10`, `python fedhetx/make_fig_adult_corrected.py` | [`results/oracle_i2_adult.json`](results/oracle_i2_adult.json), [`figs/fig_adult.pdf`](figs/fig_adult.pdf) |
| **Supplement Table** — cross-dataset $3\times 3$ grid | `make grid` (or individual grid scripts) | [`results/oracle_i2_adult.json`](results/oracle_i2_adult.json), [`results/oracle_i2_bank.json`](results/oracle_i2_bank.json), [`results/oracle_i2_heart.json`](results/oracle_i2_heart.json), [`results/adult_kruskal.json`](results/adult_kruskal.json) |
| **Bank $(5,10)$ re-run** | POSIX: `R=5 B=10 OUT=oracle_i2_bank_R5B10.json python fedhetx/bank_oracle_i2.py` <br> PowerShell: `$env:R=5; $env:B=10; $env:OUT='oracle_i2_bank_R5B10.json'; python fedhetx/bank_oracle_i2.py` | [`results/oracle_i2_bank_R5B10.json`](results/oracle_i2_bank_R5B10.json) |
| **MNIST vision audit & magnitude gate** | `python fedhetx/femnist_experiment.py` & `python fedhetx/amended_protocol.py` | [`results/mnist_fedavg_ig.json`](results/mnist_fedavg_ig.json), [`results/amended_mnist_gate.json`](results/amended_mnist_gate.json) |
| **Supplement §D** — Prop. 3 rate check & certified SDP | `python fedhetx/prop3_verify.py --reps 15000`, `python fedhetx/counterexample.py` | [`results/prop3_verify.json`](results/prop3_verify.json), [`results/counterexample.json`](results/counterexample.json) |
| **Communication / server & client timing** | `python fedhetx/deep_experiments.py`, `python fedhetx/cost_timing.py --seeds 5` | [`results/e8_cost.json`](results/e8_cost.json), [`results/cost_timing.json`](results/cost_timing.json) |
| **Camera-ready checks (Supplement §E, §G)** | `python fedhetx/camera_ready_checks.py summary` (after `coupling`, `boot`, `fedavg`, `weighted`) | [`results/camera_ready_checks.json`](results/camera_ready_checks.json), [`results/fedavg_stability10.json`](results/fedavg_stability10.json), [`results/check_parts/`](results/check_parts/) |
| **Coalition-budget sensitivity** | `python fedhetx/remaining_experiments.py m` | [`results/capgain_matched.json`](results/capgain_matched.json), [`results/m_sweep.json`](results/m_sweep.json) |

A complete per-script reference (including robustness, misspecification, and TeX/reference audit tooling) is in [`fedhetx/README.md`](fedhetx/README.md).

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="results"></a>
## 📊 Main Findings & Honest Scope

### 1. Synthetic Federations (Ground Truth Known by Construction)

400 replications, $K = 20$, $d = 20$, 6 heterogeneous features ($\tau^2 = 0.05$), typical within-client variance $\bar{v} = 0.154$ ([`results/q1.json`](results/q1.json), [`results/q1_bayes.json`](results/q1_bayes.json)):

| Estimator | Bias ($\hat{\tau}^2 - \tau^2$) | RMSE | Detection AUROC | Notes |
|---|---|---|---|---|
| Naive dispersion | `+0.152` | `0.192` | `0.651` | Unbiased for $\tau^2 + \bar{v}$; bias equals $\bar{v}$ |
| Federated-SHAP averaging | `+0.046` | `0.062` | `0.846` | Published sample-size-weighted aggregation rule |
| Size regression | `+0.024` | `0.058` | `0.742` | Regresses on $1/n_k$; misses explainer variance |
| FedHetX-DL (DerSimonian–Laird) | `+0.008` | `0.041` | `0.869` | Closed-form moment estimator |
| FedHetX-PM (Paule–Mandel) | `+0.009` | `0.045` | `0.848` | Iterative generalized-$Q$ root |
| **FedHetX-REML** | **`+0.007`** | **`0.039`** | **`0.878`** | Best frequentist estimator (`0.878` AUROC) |
| Bayesian RE *(HalfNormal(0.5))* | `+0.023` | `0.047` | `0.884` | External Bayesian comparator (`q1_bayes.json`) |
| *Oracle (true $v_k$)* | *`+0.001`* | *`0.034`* | *`0.922`* | *Theoretical upper bound (known $v_k$)* |

> [!NOTE]
> **Compute-matching crossover:** Table 1 above is not compute-matched—baselines use 5-reseed means while FedHetX uses $R + B = 25$ evaluations. Under equal evaluation budgets ([`results/revision_experiments.json`](results/revision_experiments.json)), Federated-SHAP averaging achieves `0.840–0.854` AUROC at `4–9` evaluations and **beats FedHetX below ~15 evaluations per client** (`0.860` vs. `0.865` at 15 evaluations; FedHetX reaches `0.893` at 30 and `0.914` at 60).

### 2. Calibrated Null Inference

Plugging noisy $\hat{v}_k$ into Cochran's $Q$ invalidates its asymptotic $\chi^2_{K-1}$ reference: under a true null ($\tau^2 = 0$, nominal $\alpha = 5\%$), $\chi^2$ over-rejects at `9.4%–60.1%`, and Benjamini–Hochberg cannot repair anti-conservative marginal $p$-values. Replaying the replication pipeline via parametric bootstrap restores near-nominal size (1,000 replications per cell, [`results/null_calibration.json`](results/null_calibration.json)):

| Reference & Budget $(R, B)$ | $K = 5$ | $K = 10$ | $K = 20$ | $K = 50$ | Multi-feature FDR / Power ($K=20, (5,20)$) |
|---|---|---|---|---|---|
| $\chi^2$, $(R,B) = (5,20)$ | `9.4%` | `12.9%` | `21.0%` | `27.5%` | FDR `21.8%` · Power `64.1%` · Prec. `78.2%` |
| **Calibrated**, $(R,B) = (5,20)$ | **`6.3%`** | **`7.0%`** | **`9.5%`** | **`8.7%`** | **FDR `6.6%` · Power `33.9%` · Prec. `93.4%`** |
| $\chi^2$, $(R,B) = (3,6)$ | `15.8%` | `24.9%` | `36.9%` | `60.1%` | — |
| **Calibrated**, $(R,B) = (3,6)$ | **`6.4%`** | **`7.1%`** | **`6.8%`** | **`6.1%`** | — |

The calibrated test inherits Assumption 1 (asymptotic normality of explainer replicates): under heavy-tailed $t_3$ or lognormal level noise at $(5,20), K=20$, realized size degrades from `8.4%` (Gaussian) to `18.0%` ($t_3$) and `23.8%` (lognormal).

### 3. Real-Data Audits

<div align="center">
  <img src="figs/fig_adult.png" width="820" alt="FedHetX signal fraction tracking on Adult Census Income" />
  <br />
  <sub><em><b>Adult Census</b> (10 occupational silos, 10 seeds; <a href="results/oracle_i2_adult.json"><code>results/oracle_i2_adult.json</code></a>). Left: FedHetX signal fraction I&#770;&sup2; against a high-budget reference (mean Spearman &rho; = 0.62 vs. 0.15 for normalized naive dispersion, beating naive in 10/10 seeds).</em></sub>
</div>

<br />

<div align="center">
  <img src="figs/fig_mnist.png" width="820" alt="MNIST FedAvg Integrated Gradients 7x7 audit" />
  <br />
  <sub><em><b>MNIST FedAvg MLP</b> (25 rounds, 0.927 accuracy, K = 10 non-IID Dirichlet &alpha; = 0.5, Integrated Gradients over 7&times;7 superpixels; <a href="results/mnist_fedavg_ig.json"><code>results/mnist_fedavg_ig.json</code></a>). Panels show <b>(a)</b> mean attribution magnitude, <b>(b)</b> scale-free I&#770;&sup2; (high even in near-zero-magnitude corners), and <b>(c)</b> BH-flagged regions (25 uncalibrated BH flags in this pre-rendered PNG; <code>make_fig_mnist.py</code> exports <code>figs/fig_mnist.pdf</code> with calibrated BH dropping flags to 8 with injected region 18 at p<sub>adj,cal</sub> = 0.006, and <code>amended_protocol.py</code> adds magnitude gate g = 0.05 to yield 5 flags retaining the injected patch).</em></sub>
</div>

### 4. Honest Scope ($3 \times 3$ Cross-Dataset Reference Matrix)

Because real datasets lack ground-truth $\tau^2$, estimators are evaluated across three reference targets on **Adult** ($K=10$), **Heart** ($K=4$), and **Bank** ($K=11$)—explicitly reporting every cell where FedHetX loses (Spearman $\rho$, [`supplementary.pdf`](supplementary.pdf)):

| Reference Target | Adult ($K=10$) <br> FedHetX vs. Naive | Heart ($K=4$) <br> FedHetX vs. Naive | Bank ($K=11$) <br> FedHetX vs. Naive | Target Interpretation |
|---|---|---|---|---|
| **Signal fraction ($I^2_{\text{ref}}$)** *(FedHetX target)* | ![Win](https://img.shields.io/badge/Win-0.621_vs_0.152-10B981?style=flat-square) | ![Win](https://img.shields.io/badge/Win-0.523_vs_0.273-10B981?style=flat-square) | ![Loss](https://img.shields.io/badge/Loss-0.199_vs_0.368-F43F5E?style=flat-square) <br> *(0.310 vs 0.387 at R=5,B=10)* | Proportion of cross-client variance attributable to $\tau^2$ |
| **Attribution magnitude** | ![Loss](https://img.shields.io/badge/Loss-%E2%88%920.133_vs_0.914-F43F5E?style=flat-square) | ![Loss](https://img.shields.io/badge/Loss-%E2%88%920.030_vs_0.820-F43F5E?style=flat-square) | ![Loss](https://img.shields.io/badge/Loss-%E2%88%920.177_vs_0.937-F43F5E?style=flat-square) | Raw attribution dispersion recomputed at higher budget |
| **Input-space shift (Kruskal $H$)** | ![Win](https://img.shields.io/badge/Win-%2B0.414_vs_%E2%88%920.271-10B981?style=flat-square) | ![Loss](https://img.shields.io/badge/Loss-%E2%88%920.223_vs_%2B0.007-F43F5E?style=flat-square) | ![Win](https://img.shields.io/badge/Win-%2B0.288_vs_%2B0.115-10B981?style=flat-square) | Non-parametric covariate shift across silos (aligned with neither) |

On the **Bank signal-fraction loss**: the default audit used the lowest replication budget `(R,B) = (3,6)`. Upgrading to `(5,10)` ([`results/oracle_i2_bank_R5B10.json`](results/oracle_i2_bank_R5B10.json)) improves tracking from `0.199` to **`0.310`** (vs. `0.387` naive), cuts across-seed SD from `0.293` to `0.166`, and eliminates the negative seed—but does **not** reverse the ranking.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="library-usage"></a>
## 📦 Standalone Estimator Library & Testing

The statistical estimators ([`fedhetx/estimators.py`](fedhetx/estimators.py)) and calibrated null routines ([`fedhetx/calibration.py`](fedhetx/calibration.py)) have **no `shap` or `numpy<2` restriction** and run cleanly on `numpy >= 1.24` and `scipy`.

### Core API Reference

| Symbol | Module | Purpose |
|---|---|---|
| `compute_reml_i2(y, v)` | `fedhetx` (`estimators.py`) | One-call REML $\hat{\tau}^2$, $v_{\text{typ}} = \bar{v}$, and $I^2 = \hat{\tau}^2 / (\hat{\tau}^2 + v_{\text{typ}})$ |
| `reml_tau2(y, v)`, `dl_tau2(y, v)`, `pm_tau2(y, v)` | `fedhetx` (`estimators.py`) | REML, DerSimonian–Laird, and Paule–Mandel $\hat{\tau}^2$ estimators |
| `cochran_q(y, v)` / `cochran_Q(y, v)` | `fedhetx` (`estimators.py`) | Cochran's $Q$ heterogeneity test statistic (`(Q, p)` or `(Q, df, p)`) |
| `pooled_mean`, `knapp_hartung_ci`, `wald_mu_ci` | `fedhetx` (`estimators.py`) | Random-effects pooled consensus mean $\hat{\mu}$ and CIs |
| `qprofile_tau2_ci`, `reml_profile_tau2_ci` | `fedhetx` (`estimators.py`) | Exact $Q$-profile and REML profile-likelihood intervals for $\tau^2$ |
| `calibrated_q_test`, `calibrated_flags`, `benjamini_hochberg` | `fedhetx.calibration` | Parametric-bootstrap calibrated $Q$-test + Benjamini–Hochberg adjustment |

### Minimal Python Example

```python
import numpy as np
from fedhetx import compute_reml_i2, cochran_q
from fedhetx.calibration import calibrated_flags

rng = np.random.default_rng(0)
Y = rng.normal(0.5, 0.2, size=(10, 5))          # (K, d) client mean attributions
Sigma = rng.uniform(0.01, 0.04, size=(10, 5))   # (K, d) finite-sample variance split
Omega = rng.uniform(0.005, 0.02, size=(10, 5))  # (K, d) explainer reseed variance
V = Sigma + Omega / 5                           # R = 5 reseeds

for j in range(5):
    q_stat, p_val = cochran_q(Y[:, j], V[:, j])
    tau2, v_typ, i2 = compute_reml_i2(Y[:, j], V[:, j])
    print(f"feature {j}: Q={q_stat:.2f} (chi2 p={p_val:.4f})  tau2={tau2:.4f}  I^2={i2:.1%}")

cal = calibrated_flags(Y, Sigma, Omega, R=5, B=10, alpha=0.05, n_boot=2000, seed=0)
print("Calibrated BH flags:", cal["flag_cal"])
```

### Running the Unit Test Suite

Run from the repository root (enabled by [`conftest.py`](conftest.py)) or standalone:

```bash
make test
# or directly:
python -m pytest -q fedhetx/test_estimators.py fedhetx/test_calibration.py
```

- [`fedhetx/test_estimators.py`](fedhetx/test_estimators.py): **11 correctness tests** verifying closed-form Cochran's $Q$ and DerSimonian–Laird algebra, Paule–Mandel defining root ($\text{gen } Q = K - 1$), monotonicity, zero-truncation, REML boundary slope detection, interval bracketing, Knapp–Hartung vs. Wald width, and malformed-input validation.
- [`fedhetx/test_calibration.py`](fedhetx/test_calibration.py): **5 calibration tests** verifying Benjamini–Hochberg monotonicity, asymptotic reduction to $\chi^2_{K-1}$ as $R,B \to \infty$, conservatism under noisy $\hat{v}_k$, nominal size control under $\tau^2=0$, and the non-zero p-value resolution floor $1/(n_{\text{boot}} + 1)$.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="limitations"></a>
## ⚠️ Limitations & Troubleshooting

### Verified Scope Boundaries & Limitations

| Limitation | Observed Impact & Repository Evidence | Mitigation |
|---|---|---|
| **Low replication budgets ($<15$ evals/client)** | Under compute matching, Federated-SHAP averaging beats FedHetX below ~15 evaluations per client ([`results/revision_experiments.json`](results/revision_experiments.json)) | Use $R + B \ge 15$ (e.g., $(5,10)$ or $(5,20)$) when auditing heterogeneity |
| **Non-Gaussian replicate tails** | Under $t_3$ or lognormal level noise, calibrated null size degrades from `8.4%` to `18.0%–23.8%` ([`results/null_calibration.json`](results/null_calibration.json)) | Inspect replicate distributions; use parametric bootstrap cautiously under heavy tails |
| **Scale-free $I^2$ on zero-importance features** | Background regions with near-zero magnitude can still produce large $\hat{I}^2$ and BH flags ([`results/mnist_fedavg_ig.json`](results/mnist_fedavg_ig.json)) | Apply the magnitude gate (`g = 0.05`) from [`fedhetx/amended_protocol.py`](fedhetx/amended_protocol.py) |
| **Seed-to-seed borderline flag jitter** | Single-seed FedAvg audits show Jaccard `0.375`–`0.63` on borderline features ([`results/amended_adult_stability.json`](results/amended_adult_stability.json)) | Aggregate flags across $\ge 5$ seeds with stability threshold `0.8` (`amended_jaccard = 1.0`) |
| **Small-$K$ zero boundary & Bank dataset** | At $K=5$, REML hits the $\tau^2=0$ boundary in `18.3%` of runs (`results/q2.json`); on Bank, FedHetX trails naive even at `(5,10)` (`0.310` vs `0.387`) | Report `reml_at_boundary` and $Q$-profile CIs; consult $3 \times 3$ scope matrix |

### Troubleshooting

| Symptom | Root Cause | Resolution |
|---|---|---|
| `AttributeError: module 'numpy' has no attribute 'obj2sctype'` | Running `shap==0.44.0` under NumPy $\ge 2.0$ | Create a clean venv and install `fedhetx/requirements.txt` (`numpy==1.26.4`) |
| `femnist_experiment.py` $\hat{I}^2$ shifts by up to `0.055` or CPU stalls | Multi-threaded float32 BLAS reduction order & `joblib` oversubscription | Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` before running |
| `figs/fig_adult.pdf` shows the wrong plot after manual build | `make_figures.py` overwrites `figs/fig_adult.pdf` | Always run `python fedhetx/make_fig_adult_corrected.py` **after** `make_figures.py` |
| `pytest` collection fails if package is renamed `code/` | Python standard library has a built-in `code` module | Keep package named `fedhetx/` and run `pytest` from repo root via [`conftest.py`](conftest.py) |
| Dataset download error on first real-data run | First run fetches OpenML (`adult`, `bank-marketing`, `credit-g`, `mnist_784`) and UCI Heart Disease | Ensure internet access on first run; subsequent runs reuse local scikit-learn cache |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="repository-layout"></a>
## 🗂️ Repository Layout

```text
.
├── docs/assets/            # Animated SVG hero banner, protocol GIF, section dividers, footer
├── fedhetx/                # Estimators, calibrated null, experiment pipelines, figure builders, tests
│   ├── __init__.py         # Package exports (REML, DL, PM, Cochran's Q, CIs)
│   ├── estimators.py       # Univariate random-effects meta-analysis library (no shap dependency)
│   ├── calibration.py      # Parametric-bootstrap null for Q + Benjamini–Hochberg
│   ├── requirements.txt    # Pinned reproduction environment (numpy==1.26.4, shap==0.44.0)
│   ├── ENVIRONMENT.md      # Reference hardware, OS, determinism & thread-pinning specification
│   └── README.md           # Full script-by-script reproduction reference
├── results/                # Pre-computed JSON artifacts backing every paper & supplement claim
├── figs/                   # Publication PDFs and pre-rendered PNGs
├── dashboard/              # Self-contained offline companion (index.html, build.py, template.html, README.md)
├── supplementary.pdf       # Camera-ready proofs and extended experiments
├── conftest.py             # Adds fedhetx/ to sys.path for root-level pytest discovery
├── Makefile                # One-command reproduction targets (test, synthetic, calib, real, grid, figures)
├── README.md               # English documentation (this file)
├── README.ar.md            # Native Arabic documentation (النسخة العربية)
└── LICENSE                 # MIT License
```

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="citation"></a>
## 📝 Citation, Contributing & License

### BibTeX Citation

If you use this codebase, protocol, or experimental artifacts in your research, please cite:

```bibtex
@inproceedings{fedhetx2027,
  title     = {Federated Explanations Are a Meta-Analysis: Separating Signal from Noise in Client Disagreement},
  author    = {Ahmad, Adeel and Akarma, Ali and Arief, Mansur},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

### Contributing & License

Contributions, bug reports, and reproducibility checks are welcome. Before submitting changes, run `python -m pytest -q` (all `16` analytical and calibration property checks must pass) and verify dashboard builds via `cd dashboard && python build.py`.

Released under the **MIT License** — see [`LICENSE`](LICENSE).

<br />

<div align="center">
  <img src="docs/assets/footer-banner.svg" alt="FedHetX — AAAI 2027 Main Technical Track" width="100%" />
</div>
