# Full implementation plan + honest checklist (AAAI paper)

Paper: *Identifying Heterogeneity in Federated Explanations: When Is Client
Disagreement Signal?*  Last updated 2026-07-16.

Legend:  [x] done and verified   [~] partly done   [ ] not started (YOURS)

---

## Phase 0 — Fill the holes (the modelling decisions)

- [x] **Hole 1 — generative model / effect size.** The paper HAS it: Definition 1,
      the three-level hierarchy (signal `eta_k` + data noise + explainer noise), with
      per-feature `tau^2_j` and `I^2_j` as the estimand. Effect size = per-feature
      (option (a)). *Status: written and coded. Still needs YOU to confirm you can
      defend every term to your advisor — the equation exists, the ownership must be
      yours.*
- [x] **Hole 2 — why not just bootstrap.** Answered two ways: (i) non-identifiability
      from single point explanations (Prop. 1), and (ii) the noise-separation argument
      — a naive bootstrap conflates sampling noise and explainer noise, which is
      exactly the split the paper needs. Diagnostic evidence coded.
- [ ] **Take Holes 1 & 2 to your professor before trusting them.** This is the one
      Phase-0 step no code can do. Not done.

## Phase 1 — Position / literature (2 weeks)

- [~] Core meta-analysis + small-K references are cited (DL, REML, I^2, Knapp-Hartung,
      Viechtbauer, von Hippel small-K bias).
- [ ] **Verify the federated-XAI citations** flagged `\pending` in Related Work —
      confirm each real, add 3–5 nearest papers and a one-line delta vs each.
- [ ] Confirm no 2025–2026 paper already does this decomposition (re-run the search).

## Phase 2 — Theory (the core contribution)

- [x] Proposition 1 (non-identifiability) — **full rigorous proof written** (Gaussian
      likelihood depends only on `T+V_k`; identified set contains 0 and T; Berry-Esseen
      argument closes the higher-moment loophole).
- [x] Proposition 2 (identifiability under replication) — **full proof written** (i)-(iii).
- [x] Corollary 1 — finite-`(R,B)` bias `O(1/min(R,B))`, stated and **empirically
      confirmed** (Fig. fig_rb).
- [ ] **YOU must independently verify these proofs** and transcribe them in your own
      words (AAAI prose rule). They are complete but I can make errors — check every step.
- [~] CLT / bootstrap-consistency premises are flagged as explicit assumptions with a
      KernelSHAP justification; confirm they hold for your explainer.

## Phase 3 — Simulation with known ground truth  (DONE)

- [x] Estimators implemented: DL, PM, REML, Knapp-Hartung, Q-profile, DL-Wald.
      (`code/estimators.py`)
- [x] FedHetX client replication protocol simulated. (`code/run_experiments.py`)
- [x] Q1 recovery: bias / RMSE / AUROC vs naive, size-regression, oracle. Real numbers.
- [x] Q2 small-K: zero-truncation + CI coverage across K=5,10,20,50. Real numbers.
- [x] Q3 controlled illustration: per-feature I^2 vs naive, with noisy decoys. Real.
- [x] Three publication figures generated from results. (`code/make_figures.py`)
- [x] Tables 2, 3, config table filled with real numbers. Paper compiles (8 pp).
- [x] (R,B) bias sweep -> Corollary 1 confirmed (Fig. fig_rb).
- [x] Non-identifiability demo (Prop 1 identified set) -> Fig. fig_nonident.
- [x] K-sweep consistency (K=5..100) -> Fig. fig_ksweep.
- [x] Calibration of tau2_hat vs true tau2 (incl. type-I at 0) -> Fig. fig_calibration.
- [x] Component recovery (explainer vs sample variance) -> Fig. fig_components.
- [x] Communication + runtime cost (2d+1 vs d floats; 52ms/round) -> in text.
- [ ] Optional: non-IID severity via client-size-imbalance sweep (partial: size
      imbalance already baked into n_k log-uniform[200,20000]).

## Phase 4 — Real data (DONE for one benchmark)

- [x] Real benchmark: **Adult Census Income** (48,842 rows), split by `occupation`
      into K=10 natural clients. `code/real_data_experiment.py`.
- [x] Shared global model: HistGradientBoosting (acc 0.86).
- [x] Real explainer: **KernelSHAP** per client with FedHetX reseed(R=3)+bootstrap(B=6).
- [x] Injected covariate shift on 2 features -> known-signal ground truth; both recovered.
- [x] Key real-data result: `capital-gain` has 2nd-highest naive dispersion but I^2=0.01,
      correctly NOT flagged (noise, not signal). Table `tab:adult`, Fig. `fig_adult`.
- [x] Second real benchmark: **credit-g** (German Credit) split by purpose, K=6
      tiny silos -> honestly demonstrates the small-K power limit. `real_data_general.py`.
- [x] Second explainer: **permutation importance** on Adult -> conclusions replicate
      (explainer-agnostic). Fig. fig_robustness.
- [ ] Optional further breadth: an image benchmark (FEMNIST-by-writer) with IG.

## Phase 5 — Write & polish

- [~] Abstract, intro, method, experiments drafted; numbers real where run.
- [ ] Discussion section (interpretation, practitioner guidance) — `\pending`.
- [ ] Strip the red `\pending{}` markers and the fallback style; add the official
      AAAI author kit (aaai2026.sty / .bst) before submission.
- [ ] Privacy paragraph: transmitted variance vectors leak information — either
      analyse or keep the claim observational.
- [ ] Page-limit + anonymity pass (AAAI is double-blind).

---

## Reproducibility / GitHub

- AAAI does not REQUIRE a public repo, but a code + instructions bundle materially
  helps a methods paper. For double-blind submission, attach an ANONYMISED zip as
  supplementary, or an anonymised repo link. Make the real (named) GitHub public only
  after acceptance / de-anonymisation. The `code/` folder here is already
  submission-shaped for that bundle.

## The one-line honest status

Experiments and scaffolding: real and done. Theory proofs and a real-data experiment:
not done, and these are what stand between this draft and a submittable AAAI paper.
