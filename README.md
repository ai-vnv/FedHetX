# FedHetX: Separating Signal from Noise in Federated Feature Attributions

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Framework: PyTorch | scikit-learn](https://img.shields.io/badge/Framework-PyTorch%20%7C%20scikit--learn-orange.svg)](https://pytorch.org/)
[![Status: Submitted to AAAI 2027](https://img.shields.io/badge/Conference-AAAI%202027%20Submission-purple.svg)](https://aaai.org/)

Official research codebase and statistical library for **Federated Explanations Are a Meta-Analysis: Separating Signal from Noise in Client Disagreement** (Submitted to AAAI 2027).

<p align="center">
  <img src="figs/fig_adult.png" width="850" alt="FedHetX Overview on Adult Census Income"/>
  <br>
  <em>Figure 1: Empirical separation of genuine feature reliance differences (τ²) from finite-sample explainer noise (vₖ) across 10 occupational silos on the Adult Census Income dataset. Standard cross-client dispersion (red) dramatically overstates disagreement on noisy features like capital-gain, whereas FedHetX (blue) isolates the true signal fraction (I²).</em>
</p>

---

## 📌 Why FedHetX? The Core Challenge in Federated Explainability

When multiple clients in a federated learning network compute local feature attributions (e.g., via `SHAP` or `Integrated Gradients`) for a collaboratively trained model, those explanations inevitably disagree across silos. 

Current federated explainability (`FedXAI`) pipelines resolve this disagreement in one of two flawed ways:
1. **Averaging:** They aggregate local explanations across clients into a single global vector, silently assuming that all disagreement is random noise to be washed away.
2. **Naive Dispersion:** They measure the raw sample standard deviation across client attributions, assuming that all disagreement reflects genuine cross-population heterogeneity.

<p align="center">
  <img src="figs/fig_nonident.png" width="750" alt="Unidentifiability of Single-Point Explanations"/>
  <br>
  <em>Figure 2: The Unidentifiability Barrier. From a single point attribution per client (left), true heterogeneity (τ²) cannot be mathematically separated from local sampling noise (vₖ) and explainer Monte Carlo noise (σ²_alg). FedHetX restores identifiability via a lightweight local replication protocol (right).</em>
</p>

### The Random-Effects Meta-Analysis Formulation

We formalise federated explanation disagreement as a hierarchical variance decomposition. For client k in {1, ..., K} and feature j, the observed local point attribution is governed by a three-part additive error structure:

```math
\hat{\phi}_{k,j} = \theta_j + \eta_{k,j} + \varepsilon_{k,j} + \xi_{k,j}
```

Where each variance component represents a distinct physical mechanism:
- **θⱼ (Global Average):** The true consensus attribution for feature j across the entire federation.
- **ηₖ ~ N(0, τ²):** **True Cross-Client Heterogeneity** arising from genuine distribution shifts across distinct client populations.
- **εₖ ~ N(0, vₖ):** **Finite-Sample Sampling Noise** arising from the limited local dataset size (nₖ) at client k.
- **ξₖ ~ N(0, σ²_alg):** **Algorithmic Explainer Noise** inherent to Monte Carlo perturbation explainers such as KernelSHAP.

Because the central server observes only the combined sum, the true signal variance τ² is strictly **unidentifiable** from standard aggregation payloads. `FedHetX` introduces a local replication budget of (R, B) evaluations (R explainer reseeds, B local data bootstraps) to estimate within-client variance vₖ, enabling the server to solve **Restricted Maximum Likelihood (`REML`)** profile score equations and compute the true signal fraction:

```math
I^2_j = \frac{\tau_j^2}{\tau_j^2 + v_{\text{typical}, j}}
```

---

## 🚀 Python Library Usage (`estimators.py`)

You can directly import our statistical estimators to audit feature attribution disagreement across your own federated or multi-site pipelines in just 6 lines of Python:

```python
import numpy as np
from code.estimators import compute_reml_i2, cochran_q

# Example: 10 federated clients auditing 5 model features
# Y: shape (K, d) — mean point attributions per client
# V: shape (K, d) — empirical within-client variances estimated via replication
Y = np.random.normal(loc=0.5, scale=0.2, size=(10, 5))
V = np.random.uniform(0.01, 0.05, size=(10, 5))

for j in range(5):
    # 1. Compute Cochran's Q test for significant heterogeneity
    q_stat, p_val = cochran_q(Y[:, j], V[:, j])
    
    # 2. Decompose variance using Restricted Maximum Likelihood (REML)
    tau2, v_typ, i2 = compute_reml_i2(Y[:, j], V[:, j])
    
    print(f"Feature {j} | Cochran Q p-val: {p_val:.4f} | True Signal Fraction (I²): {i2:.1%}")
```

---

## 📊 Comprehensive Empirical Benchmarks

### 1. Deep Learning Vision Audit (`MNIST FedAvg MLP`)
We trained a `784-64-1` MLP by genuine FedAvg (25 rounds, 0.927 accuracy) across K=10 non-IID Dirichlet partitions (α=0.5) over the digit classes, and decomposed `Integrated Gradients` attributions pooled to 49 (`7 × 7`) superpixels. When we injected a targeted 2× intensity shift into a specific superpixel region for half the federation:

<p align="center">
  <img src="figs/fig_mnist.png" width="820" alt="MNIST FedAvg Integrated Gradients Audit"/>
  <br>
  <em>Figure 3: Deep Learning Vision Audit. While naive cross-client dispersion highlights spurious edge and background superpixels driven by limited local sample sizes (middle), FedHetX (I²) cleanly isolates the true injected heterogeneous region (right) with p = 7.9 × 10⁻¹⁸.</em>
</p>

### 2. Tabular Natural-Heterogeneity Benchmarks (`Adult Census`)
On real-world tabular federations where clients correspond to distinct occupations, `FedHetX` recovers the oracle attribution-heterogeneity ranking far better than naive dispersion:

| Dataset | Federation Scale | Model & Explainer | Naive Dispersion vs. Oracle | FedHetX (I²) vs. Oracle | Performance Gain |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Adult Census Income** | K=10 Occupations | `HistGradientBoosting` + `KernelSHAP` | ρ = +0.280 | **ρ = +0.768** | **2.7× better tracking** |
| **Synthetic Federations** | K=20 Silos | Analytical Linear Model | AUROC 0.651 | **AUROC 0.878** | **+22.7 points AUROC** |

> **Bank Marketing (`K=11`, a harder, mixed case — reported honestly.)** On Bank Marketing (`results/bank.json`), the two heterogeneity signals diverge. `FedHetX` tracks *input-space* client heterogeneity (Kruskal–Wallis H across silos) better than naive dispersion (Spearman ρ ≈ **0.29 vs 0.12**). However, on this dataset naive dispersion happens to align tightly with the oracle *attribution* spread (ρ ≈ **0.94** vs **−0.18** for FedHetX I²), so `FedHetX` does **not** improve oracle-attribution tracking here. We report this openly: it is a concrete instance of the paper's own caveat that I² is a scale-free relative index and must be read alongside attribution magnitude and τ². The full per-seed, per-feature numbers (natural and injected, 5 seeds each) are in `results/bank.json`.

---

## 📈 Statistical Calibration & Replication Trade-offs

<p align="center">
  <img src="figs/fig_calibration.png" width="410" alt="Statistical Coverage and Calibration"/>
  <img src="figs/fig_rb.png" width="410" alt="Replication Budget Phase Diagram"/>
  <br>
  <em>Figure 4: (Left) Small-sample Knapp-Hartung intervals restore nominal 95% coverage across cross-silo regimes (K in [5, 20]), overcoming DerSimonian-Laird truncation bias. (Right) Phase diagram of the (R, B) replication budget showing that modest local compute (R=5, B=10) achieves near-oracle estimation accuracy.</em>
</p>

---

## 🛠️ Repository Structure & Reproducibility Suite

```text
├── code/                         # Core statistical estimators, benchmarking pipelines, and requirements
├── figs/                         # High-resolution publication PDFs and web-ready PNGs of all figures
└── results/                      # Pre-computed JSON/NPY arrays from all empirical benchmark runs
```

### Quick Start Instruction Suite

All experiments are bit-reproducible across independent seeds. All commands below are run **from the repository root** (so that `from code.estimators import ...` resolves to this package). To regenerate the complete empirical suite and publication figures from scratch:

```bash
# 1. Clone the anonymous repository or unpack the code zip and install dependencies
git clone https://anonymous.4open.science/r/FEDHTEX-2D76/  # Or unpack code_and_data.zip
cd FEDHTEX-2D76
pip install -r code/requirements.txt

# 2. Run the real-world tabular benchmarks
python code/adult_natural.py        # Adult, K=10 occupations, natural heterogeneity (Spearman rho vs oracle)
python code/real_data_experiment.py # Adult, K=10, injected-shift recovery (paper Q3)
python code/bank_experiment.py      # Bank Marketing, K=11 occupations

# 3. Run the deep learning vision audit (FedAvg MLP + Integrated Gradients)
python code/femnist_experiment.py

# 4. Run the synthetic Monte-Carlo suite (paper Q1/Q2) and the deep battery (E4-E8)
python code/run_experiments.py
python code/deep_experiments.py

# 5. Regenerate all publication figures from results/*.json
python code/make_figures.py
python code/make_figures2.py
```

---

## 📡 Communication & Computational Overhead

`FedHetX` operates as a non-intrusive post-hoc auditing layer without modifying the underlying federated training protocol. Each participating client k transmits a compact tuple of length 2d + 1 per explanation target:

```math
\text{Payload}_k = (\hat{\phi}_k, \hat{v}_k, n_k)
```

For a model with d=20 features, this corresponds to transmitting exactly **41 floating-point numbers** per client—a modest 2.05× overhead compared to standard aggregation pipelines (`20 floats`), with **zero additional communication rounds** between the server and clients. On the central server, solving the REML profile score equations and computing small-sample Knapp-Hartung intervals executes in approximately **`52 ms`** across K=20 clients on a standard laptop CPU.

---

## 📄 License

This repository is released under the **MIT License**. See the `LICENSE` file for details.
