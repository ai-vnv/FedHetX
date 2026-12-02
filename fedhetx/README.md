# FedHetX — reproduction package

Code for *"Federated Explanations Are a Meta-Analysis: Separating Signal from
Noise in Client Disagreement."*

> The package is named `fedhetx`, **not** `code`: a top-level `code/` package
> shadows the Python standard-library `code` module, which silently breaks
> `pytest` collection and any `import code` in a dependency.

## Setup

```bash
python -m venv .venv && .venv/Scripts/activate   # source .venv/bin/activate on POSIX
pip install -r requirements.txt
```

Python 3.11, CPU only. The full reproduction (`make reproduce`) takes roughly
**2 hours**; the KernelSHAP audits dominate and everything else is minutes or
seconds. Every script sets an explicit seed, so results are reproducible.
Per-stage timings, hardware and OS are in [ENVIRONMENT.md](ENVIRONMENT.md).

> **Install the pins into a clean environment.** Two pins are load-bearing.
> `numpy` must stay `<2`: `shap` calls `np.obj2sctype`, removed in NumPy 2.0, so
> every KernelSHAP experiment raises `AttributeError` on a NumPy 2.x
> interpreter. And `shap` must be `0.44.0` — the version every file in
> `results/` was produced under; later 0.5x releases changed `KernelExplainer`
> internals and do not reproduce the released numbers. The estimator library and
> its tests have no such constraint.

The real datasets are fetched automatically from OpenML at run time
(`adult` v2, `credit-g` v1, `mnist_784` v1) — an internet connection is required
on first run.

## Which command produces which artifact

| Paper artifact | Command | Writes |
|---|---|---|
| **Table 1** (Q1 recovery: bias / RMSE / AUROC) | `python run_experiments.py` | `results/q1.json` |
| **Q2** (small-$K$: boundary rate by REML slope test, KH coverage) | `python run_experiments.py` | `results/q2.json` (`figs/fig_smallk.pdf` is not in the paper) |
| **Figure 2** (null calibration + compute-matched AUROC) | `python null_calibration.py`, `python revision_experiments.py`, then `python make_figures3.py` | `figs/fig_revision.pdf` (the paper's `fig_heterogeneity.pdf`) |
| **Figure 3** (Adult signal fraction vs high-budget reference, 10 seeds) | `python oracle_i2.py --seeds 10` (or `oracle_i2_seed.py`, one process per seed), then `python make_fig_adult_corrected.py` | `results/oracle_i2_adult.json`, `figs/fig_adult.pdf` |
| **Table 2** (Adult injected-shift flags) | `python real_data_experiment.py` | `results/adult_real.json` |
| **Prop. 3 rate check** (bias $\times\min(R,B)$ constant) | `python run_experiments.py` | `results/rb.json`, `figs/fig_rb.pdf` |
| **Prop. 3 predicted vs observed bias** (supplement §D) | `python prop3_verify.py --reps 15000` | `results/prop3_verify.json` |
| **Genuinely-federated audit** (FedAvg $f$, acc 0.81) | `python fedavg_experiment.py` | `results/fedavg.json` |
| **Non-tabular benchmark** (MNIST, FedAvg-MLP acc 0.927, Integrated Gradients) | `python femnist_experiment.py` | `results/mnist_fedavg_ig.json`, `figs/fig_mnist.pdf` |
| **Bootstrap-validity check** (Assumption 2b) | `python hole2_bootstrap.py` | `results/hole2.json` |
| **Supplementary**: $K$-sweep, calibration, components, non-IID | `python deep_experiments.py` | `results/e5_ksweep.json`, `e7_calibration.json`, `e6_components.json`, `noniid.json` |
| **Supplementary**: 2nd dataset + 2nd explainer | `python real_data_general.py` | `results/real_credit-g_kernelshap.json`, `results/real_adult_permutation.json` |
| **Communication / runtime** (61 vs 20 floats; 98 ms/round) | `python deep_experiments.py` | `results/e8_cost.json` |
| **Client wall-clock** (complete K=10 Adult audit at (R,B)=(3,6) and (5,10), serial) | `python cost_timing.py --seeds 5` | `results/cost_timing.json` |
| **FedAvg audit stability** (Jaccard 0.63 over seeds) | `python fedavg_stability.py` | `results/fedavg_stability5.json` |
| **Coalition-budget sensitivity** (matched **and** unmatched arms) | `python remaining_experiments.py m` | `results/capgain_matched.json`, `results/m_sweep.json` |
| **Null calibration** (size of the heterogeneity test, chi2 vs bootstrap) | `python null_calibration.py` | `results/null_calibration.json`, `figs/fig_revision.pdf` |
| **Joint K x (R,B) grid**, compute-matched frontier, bootstrap consistency, DP sweep | `python revision_experiments.py` | `results/revision_experiments.json`, `results/noniid.json` |
| **Certified d=2 counterexample** (SDP primal + dual certificate) | `python counterexample.py` | `results/counterexample.json` |
| **Effect-size sweep** (Adult, shift magnitude 1.0-2.2x) | `python effect_size_adult.py` | `results/effect_size_adult.json`, `figs/fig_effect.pdf` |
| **Reference verification** (CrossRef + arXiv) | `python verify_refs.py` | `results/ref_verification.json` |
| **Powered eps-xi independence test** (B=60, permutation p) | `python eps_xi_powered.py` | `results/eps_xi_powered.json` |
| **Bayesian comparator on Q1** (published external baseline) | `python bayes_comparator.py` | `results/q1_bayes.json` |
| **Camera-ready checks** (exact-KernelSHAP eps-xi correlation, silo vs D_k bootstrap and 10 seeds, FedAvg 10-seed stability, published rule on Adult) | `python camera_ready_checks.py {coupling RANK, boot SEED, fedavg, weighted SEED, summary}` | `results/camera_ready_checks.json`, `results/fedavg_stability10.json`, `results/check_parts/` |
| **Shift-magnitude power curve** (Adult, scale 1.1–2.5) | `python power_curve_adult.py` | `results/power_curve_adult.json` |
| **Full-covariance T pilot** (multivariate heterogeneity) | `python mv_T_pilot.py` | `results/mv_T_pilot.json` |
| **MNIST panel figure** | `python make_fig_mnist.py` | `figs/fig_mnist.pdf` |
| **Cross-dataset grid**, signal-fraction cells | `python {bank,heart}_oracle_i2.py` | `results/oracle_i2_{bank,heart}.json` |
| **Bank higher-budget re-run** (supplement Table 1, panel a) | `R=5 B=10 OUT=oracle_i2_bank_R5B10.json python bank_oracle_i2.py` | `results/oracle_i2_bank_R5B10.json` |

Full suite (from the repository root):

```bash
export OMP_NUM_THREADS=1     # required: see ENVIRONMENT.md
make reproduce    # tests + synthetic + calib + real + grid + figures
```

or, without `make`:

```bash
python fedhetx/run_experiments.py && python fedhetx/deep_experiments.py && \
python fedhetx/real_data_experiment.py && python fedhetx/real_data_general.py && \
python fedhetx/fedavg_experiment.py && python fedhetx/hole2_bootstrap.py && \
python fedhetx/make_figures.py && python fedhetx/make_figures2.py
```

## Files

**Core**
- `estimators.py` — DerSimonian-Laird, Paule-Mandel, REML, Cochran's Q,
  Knapp-Hartung, Q-profile and profile-likelihood intervals. Textbook machinery,
  cited in-file, input-validated, covered by `test_estimators.py`.
- `run_experiments.py` — generative model (Definition 1), FedHetX client
  replication, Q1/Q2, and the (R,B) sweep.
- `test_estimators.py` — correctness tests (see Tests below).

**Calibrated inference**
- `calibration.py` — the parametric-bootstrap null for Cochran's Q under plug-in
  within-client variances, plus Benjamini-Hochberg. The chi2 reference is
  anti-conservative once v_k is estimated rather than known; this module
  references Q against the distribution it actually has. Requires the client to
  report the variance *split* (sigma_hat, omega_hat), which is why the payload is
  3d+1 rather than 2d+1 floats.
- `null_calibration.py` — measures the realised size of both references under a
  true null, under non-Gaussian level noise, and the FDR/power of the resulting
  BH flag set.
- `revision_experiments.py` — non-IID sweep with error bars, the joint K x (R,B)
  grid, the compute-matched AUROC frontier, the bootstrap-consistency check for
  the mean-absolute functional, and the differential-privacy utility sweep.
- `counterexample.py` — solves the d=2 SDP of the supplement and emits a dual
  certificate, so the maximum is certified rather than asserted.
- `effect_size_adult.py` — detection power as a function of injected shift
  magnitude on Adult.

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
- `remaining_experiments.py` — coalition-budget sweep (both arms, see below);
  IG variance scaling.

**Figures and tooling**
- `make_figures.py`, `make_figures2.py` — every figure, from `results/*.json`.
- `verify_refs.py` — checks references.bib against CrossRef / arXiv. Verdicts are
  `OK` / `REVIEW` / `NO_MATCH` / `NO_NET`; `REVIEW` means "open it by hand", not
  "wrong" — preprint-vs-proceedings years and accented surnames land there.
- `audit_tex.py` — LaTeX audit: captions, labels, dangling refs, uncited bib
  keys, missing graphics, suspicious unescaped `%`.
- `fix_wrap.py` — enforces one-paragraph-per-line in a .tex file.
- `make_fig_adult_corrected.py` — the paper's Figure 3. Run it after
  `make_figures.py`, which writes a different plot to the same file name.

### Coalition-budget sweep: two arms

`python remaining_experiments.py m` runs the sweep twice, because the two arms
answer different questions and only one of them is the sensitivity analysis:

- **matched** (`capgain_matched.json`) — the audited subsample and every
  bootstrap resample are drawn *once* and reused at every `m`, so the only thing
  varying is the coalition budget. This is the arm quoted in the paper:
  Jaccard 1.0 (identical flag sets at `m` = 100, 500, 2000), max |ΔI²| = 0.039
  on `sex`.
- **unmatched** (`m_sweep.json`) — subsamples are redrawn at each `m`, so the
  sweep confounds coalition budget with local resampling. Jaccard 0.857
  (`capital-loss` enters at `m`=2000), max |ΔI²| = 0.327 on `sex`. The roughly
  eightfold larger excursion is a *resampling* effect, not an `m` effect.

## Reproducibility notes

- Seeds are fixed in each entry point; re-running reproduces the reported
  numbers exactly (Monte-Carlo cells are averaged over 400–600 repetitions).
- Reported variability: Table 1 gives AUROC $\pm$ std over repetitions.
- No GPU. No training beyond `fedavg_experiment.py` (40 rounds, logistic
  regression) and one HistGradientBoosting fit.

## Tests

All three invocations work, from the repository root or from inside `fedhetx/`:

```bash
make test                          # or: python -m pytest -q
python -m pytest fedhetx/test_estimators.py
python fedhetx/test_estimators.py  # no pytest needed
```

Eleven correctness tests pin each estimator to a value derived independently of the
implementation: Cochran's Q and DerSimonian-Laird against closed-form algebra,
Paule-Mandel against its own defining equation (generalised Q = df), plus
monotonicity, truncation-at-zero, the REML boundary slope test, interval
bracketing, and input validation. `test_calibration.py` adds five tests of the
calibrated null.

## One-command reproduction

`make reproduce` runs tests, all synthetic experiments, all real-data
experiments, the cross-dataset grid, and regenerates every figure (~2 h, CPU
only). It needs no LaTeX.
