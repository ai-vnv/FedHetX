# FedHetX — reproduction package

Code for *"Federated Explanations Are a Meta-Analysis: Separating Signal from
Noise in Client Disagreement."*

**Anonymity note.** This directory is the artifact for double-blind submission.
Ship it as a stripped zip in the supplementary, or via Anonymous GitHub. Do **not**
attach a named GitHub link before acceptance.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.11. All experiments are single-threaded and run on a laptop CPU; the
whole suite reproduces in roughly 5 minutes. Every script sets an explicit seed,
so results are bit-reproducible.

The two real datasets are fetched automatically from OpenML at run time
(`adult` v2, `credit-g` v1) — an internet connection is required on first run.

## Which command produces which artifact

| Paper artifact | Command | Writes |
|---|---|---|
| **Table 1** (Q1 recovery: bias / RMSE / AUROC) | `python run_experiments.py` | `results/q1.json` |
| **Figure 3** (Q2 small-$K$: truncation + KH coverage) | `python run_experiments.py` then `python make_figures.py` | `results/q2.json`, `figs/fig_smallk.pdf` |
| **Figure 4** (Q3 Adult real-data audit) | `python real_data_experiment.py` then `python make_figures.py` | `results/adult_real.json`, `figs/fig_adult.pdf` |
| **Figure 2** (Prop. 1 identified set) | `python deep_experiments.py` then `python make_figures2.py` | `results/e4_nonident.json`, `figs/fig_nonident.pdf` |
| **Prop. 3 rate check** (bias $\times\min(R,B)$ constant) | `python run_experiments.py` | `results/rb.json`, `figs/fig_rb.pdf` |
| **Genuinely-federated audit** (FedAvg $f$, acc 0.81) | `python fedavg_experiment.py` | `results/fedavg.json` |
| **Non-tabular benchmark** (MNIST, FedAvg-MLP acc 0.927, Integrated Gradients) | `python femnist_experiment.py` | `results/mnist_fedavg_ig.json`, `figs/fig_mnist.pdf` |
| **Bootstrap-validity check** (Assumption 2b) | `python hole2_bootstrap.py` | `results/hole2.json` |
| **Supplementary**: $K$-sweep, calibration, components, non-IID | `python deep_experiments.py` | `results/e5_ksweep.json`, `e7_calibration.json`, `e6_components.json`, `noniid.json` |
| **Supplementary**: 2nd dataset + 2nd explainer | `python real_data_general.py` | `results/real_credit-g_kernelshap.json`, `results/real_adult_permutation.json` |
| **Communication / runtime** (41 vs 20 floats; 52 ms/round) | `python deep_experiments.py` | `results/e8_cost.json` |
| **FedAvg audit stability** (Jaccard 0.62 over 3 seeds) | see `fedavg_experiment.run(seed=s)` for s=0,1,2 | `results/fedavg_stability.json` |
| **Reference verification** (CrossRef + arXiv + doi.org) | `python verify_refs.py` | `results/ref_verification.json` |
| **Powered eps-xi independence test** (B=60, permutation p) | `python eps_xi_powered.py` | `results/eps_xi_powered.json` |
| **Bayesian comparator on Q1** (published external baseline) | `python bayes_comparator.py` | `results/q1_bayes.json` |
| **Shift-magnitude power curve** (Adult, scale 1.1–2.5) | `python power_curve_adult.py` | `results/power_curve_adult.json` |
| **Full-covariance T pilot** (multivariate heterogeneity) | `python mv_T_pilot.py` | `results/mv_T_pilot.json` |
| **MNIST panel figure** | `python make_fig_mnist.py` | `figs/fig_mnist.pdf` |

Full suite:

```bash
python run_experiments.py && python deep_experiments.py && \
python real_data_experiment.py && python real_data_general.py && \
python fedavg_experiment.py && python hole2_bootstrap.py && \
python make_figures.py && python make_figures2.py
```

## Files

**Core**
- `estimators.py` — DerSimonian-Laird, Paule-Mandel, REML, Cochran's Q,
  Knapp-Hartung, Q-profile and profile-likelihood intervals. Textbook machinery,
  cited in-file, input-validated, covered by `test_estimators.py`.
- `run_experiments.py` — generative model (Definition 1), FedHetX client
  replication, Q1/Q2, and the (R,B) sweep.
- `test_estimators.py` — correctness tests (see Tests below).

**Experiments**
- `deep_experiments.py` — non-identifiability set, K-sweep, component recovery,
  calibration, communication/runtime cost.
- `real_data_experiment.py` — Adult audit (KernelSHAP).
- `real_data_general.py` — German Credit, and the permutation-importance explainer.
- `fedavg_experiment.py` — genuine FedAvg training, then the audit.
- `fedavg_stability.py` — 5-seed per-feature flag-frequency stability.
- `femnist_experiment.py` — MNIST + Dirichlet split + FedAvg + Integrated Gradients.
- `hole2_bootstrap.py` — bootstrap-consistency check for mean-absolute SHAP.
- `measure_eps_xi.py` — measures the eps-xi correlation KernelSHAP induces.
- `misspecification.py` — breaks Definition 1 (correlated noise, heavy tails).
- `fdr_dependence.py` — realised FDR of BH vs BY under feature dependence.
- `amended_protocol.py` — magnitude gate and stability rule evaluation.
- `remaining_experiments.py` — explainer-budget sweep; IG variance scaling.

**Figures and tooling**
- `make_figures.py`, `make_figures2.py` — every figure, from `results/*.json`.
- `verify_refs.py` — checks references.bib against CrossRef / arXiv / doi.org.
- `audit_tex.py` — LaTeX audit: captions, labels, refs, unescaped %, wrapping.
- `fix_wrap.py` — enforces one-paragraph-per-line in a .tex file.
- `make_anon_bundle.py` — builds the anonymised double-blind supplement.
- `check_anon.py` — leak-checks that bundle before you submit it. Run it every
  time you rebuild: it fails loudly on any identifying string or sensitive doc.

## Reproducibility notes

- Seeds are fixed in each entry point; re-running reproduces the reported
  numbers exactly (Monte-Carlo cells are averaged over 400–600 repetitions).
- Reported variability: Table 1 gives AUROC $\pm$ std over repetitions.
- No GPU. No training beyond `fedavg_experiment.py` (40 rounds, logistic
  regression) and one HistGradientBoosting fit.

## Tests

```bash
python test_estimators.py      # or: make test
```

Ten correctness tests pin each estimator to a value derived independently of the
implementation: Cochran's Q and DerSimonian-Laird against closed-form algebra,
Paule-Mandel against its own defining equation (generalised Q = df), plus
monotonicity, truncation-at-zero, interval bracketing, and input validation.

## One-command reproduction

`make all` runs tests, all synthetic experiments, all real-data experiments,
regenerates every figure, and compiles the paper (~15 min, CPU only).
`make anon` builds the anonymised double-blind supplement.
