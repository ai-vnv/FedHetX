# Provenance and honest status — read before reviewing

This artifact accompanies *"Federated Explanations Are a Meta-Analysis: Separating
Signal from Noise in Client Disagreement."* It is provided for review. Two
questions usually get asked first; both are answered here without spin.

## 1. Are the experiments real?

**Yes.** Every number in the manuscript was produced by the code in `code/`.

- Seeds are fixed in each entry point; re-running reproduces the reported values.
- Verification performed: the (R,B) sweep re-ran and reproduced
  `[0.0078, 0.0055, 0.0028, 0.0015, 0.0028]` exactly; a Q1 cell re-ran at 120
  reps and gave naive bias `+0.151` / RMSE `0.192` / AUROC `0.66` against the
  paper's `+0.152` / `0.192` / `0.65` (400 reps) — identical within Monte-Carlo error.
- The estimators were validated against a hand-computed meta-analysis example:
  DerSimonian–Laird matches to machine precision; Paule–Mandel satisfies its
  defining equation (generalised Q = df = 4.00000).
- `code/README.md` maps every table and figure to the command that produces it.
  The full suite reproduces in ~5 minutes on a laptop CPU. No GPU.

Do not take this on faith: run two commands from `code/README.md` and compare.

## 2. Who wrote the prose?

**The manuscript prose is AI-generated and has NOT yet been rewritten by the
author.** This is disclosed deliberately.

- The original draft (Definition 1, Propositions 1–2, structure, abstract
  skeleton) was machine-generated before the current work.
- Subsequently machine-written: the Assumption 2(b)/bootstrap paragraph, the
  related-work positioning, the FedAvg subsection and its stability paragraph,
  Proposition 3's statement and proof, the naive-baseline text, the Q1/Q2/Q3
  results narratives, Discussion, Conclusion, Limitations, and the abstract's
  results sentences.

AAAI prohibits LLM-generated text except where the text is itself the
experimental object. **The paper is therefore not submittable as written.** The
required remedy is a full rewrite of the prose by the author. The mathematics,
the numbers, the structure, and the code are products of the work and can stand;
the sentences cannot.

## 3. Reference integrity

All 25 entries in `references.bib` were checked against live doi.org / CrossRef /
arXiv (`code/verify_refs.py`, output in `results/ref_verification.json`).

- 13 DOIs resolve and titles match.
- 2 resolve with upstream-truncated titles (ACM stores `"Why Should I Trust
  You?"` without its subtitle) — the bib entries are correct.
- 10 are arXiv/conference entries without DOIs, verified via the arXiv API.
- **Zero fabricated references; zero incorrect DOIs.**

## 4. Known weaknesses (not hidden)

- Propositions 1–2 are classical random-effects results transplanted to a new
  domain; reviewers may fairly call the technical novelty limited. Proposition 3
  (the (R,B)–K interaction) is the distinctive piece and is explicitly labelled
  **informal**: a second-order expansion establishing the rate, constants left open.
- Empirical scope: two tabular benchmarks (Adult, German Credit), a genuine
  FedAvg tabular run, and one non-tabular benchmark (MNIST, Dirichlet split,
  FedAvg-trained MLP, Integrated Gradients). No text/graph data.
- The MNIST audit exposes a real limitation of the method: I^2 and Cochran's Q are
  SCALE-FREE, so 9 of 25 post-BH flags land on regions whose attribution magnitude
  is <5% of the largest, and the six highest-I^2 regions are near-zero background
  pixels. I^2 must be read with tau^2 and magnitude. Reported, not suppressed.
- The FedAvg audit is **only partially stable**: injected features recover in 3/3
  seeds and five features always flag, but three borderline features flip across
  seeds (Jaccard 0.62). Reported in the paper rather than tuned away.
- On German Credit (K=6) the method is underpowered and the strongest injected
  feature reaches only p_adj = 0.08. Reported, not suppressed.
- Bootstrap validity (Assumption 2b) was **tested, not assumed**, and the test was
  then repeated at high resolution to settle it. With M=B=100 over three
  independent seeds (`results/hole2_definitive.json`), the bootstrap-SE / true-SE
  ratio is **1.072 ± 0.040 for near-null features** (the |·| kink, where failure
  was predicted) and **0.985 ± 0.058 for signal features**. Both are ≈1.0; the
  null ratio is if anything marginally *conservative*. An earlier low value
  (0.71) seen in a single cell of `hole2.json` at one seed did **not** replicate
  and was Monte-Carlo noise — it should not be cited as evidence of a kink
  failure. We therefore claim **no** bootstrap failure. No theoretical guarantee
  is established either; consistency for non-smooth attribution functionals
  remains open.
- FedAvg audit stability was measured over **five** seeds
  (`results/fedavg_stability5.json`): per-feature flag frequency shows every
  feature with I² > 0.55 flags in 5/5 runs, while the three unstable features all
  sit at I² ≤ 0.41 with a standard deviation nearly as large as their mean.
  Instability is confined to the marginal band (overall Jaccard 0.62). A
  summary-level median-p "ensemble" was tried and did **not** demonstrably
  stabilise the set; a true averaged-attribution ensemble has not yet been run.
- The naive baseline is a construct, not a published method — stated as such in
  the paper after a search found no federated-XAI paper explicitly reporting
  cross-client dispersion as a heterogeneity statistic.
- Format: the fallback LaTeX style approximates AAAI density; the official
  `aaai2026.sty` author kit has not been applied and page counts will shift.

- Protocol amendments (reviewer Tier 2.1) were implemented and evaluated:
  (a) MAGNITUDE GATE -- promoted into Algorithm 1. On MNIST it resolves the
      scale-free pathology outright: at gate=0.05 the nine negligible-magnitude
      flags drop to ZERO while the injected region is retained, and the same
      holds for every gate in [0.05, 0.30] (results/amended_mnist_gate.json).
  (b) STABILITY RULE -- promoted into Algorithm 1 as optional/recommended. It
      MITIGATES BUT DOES NOT REMOVE the instability: over ten seeds, applying
      the rule (c=0.8) within two DISJOINT groups of five raises agreement
      between the two outputs from Jaccard 0.62 to 0.83. The five-feature core
      is identical in both; one boundary feature (age, seed-frequency 0.6)
      clears the threshold in one group only. Residual instability is pushed
      from per-seed to per-group, not eliminated. Cost is S x explainer runs.
      (results/amended_adult_stability.json)
- Table 1 now carries Monte-Carlo standard errors. A PAIRED test (both
  estimators see identical federations) shows REML's RMSE advantage is real
  (-0.0018 +/- 0.0005, t=-3.5) but its apparent BIAS advantage is not
  (-0.0001 +/- 0.0003, t=-0.4). Only the RMSE claim is made.
- Truncation (Algorithm 1) measured: fires 0-2% at rho=0.1 but 42% at rho=0.98,
  inflating v_hat up to 2.3x and biasing tau^2 downward. On Adult it fires for
  one feature (sex), shifts I^2 by 0.012, flips no verdict; capital-gain has
  rho~0 and is unaffected -- so the headline anecdote is NOT a truncation
  artifact (results/truncation.json, truncation_adult.json).
- PAGE COUNT: main.pdf is currently 9 pages in the fallback style after adding
  the reviewer-mandated content. Reaching 8 requires the official AAAI kit
  (denser) or moving a result to the supplement. Do not assume 8.

- MISSPECIFICATION (reviewer Tier 1.1) -- Definition 1 was deliberately broken
  (results/misspecification.json):
  (a) HEAVY TAILS: benign. Replacing Gaussian eta_k with t_3 or a centred
      lognormal of equal variance leaves bias unchanged (+0.005 / +0.007 vs
      +0.006) and costs modest detection (AUROC 0.87 -> 0.82).
  (b) CORRELATED eps-xi: SERIOUS. Definition 1 assumes independence. As the
      correlation grows the estimator degrades sharply:
          rho   = 0.0    0.3    0.6    0.9
          bias  = +.006  +.032  +.069  +.117
          AUROC = 0.876  0.814  0.739  0.640
      At rho=0.9 detection is no better than the naive measure FedHetX exists
      to correct. Perturbation-based explainers (KernelSHAP) resample local
      data internally and plausibly induce this correlation.
      MEASURED (results/eps_xi_correlation.json): on the Adult flagship client,
      a crossed design (B=14 bootstrap resamples x R=8 seeds, KernelSHAP m=100)
      gives mean|corr(|eps|, sd_xi)| = 0.213 and max = 0.501. Against a NULL
      simulation (true correlation = 0, same B and feature count) which predicts
      mean|r| = 0.225 (95% range 0.121-0.344) and max|r| = 0.484, these give
      p = 0.56 and p = 0.43. => NO EVIDENCE of eps-xi correlation; the observed
      values are indistinguishable from pure noise. CAVEAT: the test is
      UNDERPOWERED at B=14 -- it cannot exclude moderate correlation (~0.3), but
      it does exclude the severe rho ~ 0.6-0.9 regime that collapses FedHetX to
      the naive baseline. A properly powered test needs B >= 50.
- FDR UNDER DEPENDENCE (reviewer Tier 2.3) -- measured, not assumed
  (results/fdr_dependence.json). Benjamini-Hochberg's realised FDR is 0.038
  against a nominal 0.05 even at feature equicorrelation 0.7; equicorrelation
  is positive dependence (PRDS), the condition under which BH is provably
  valid. Benjamini-Yekutieli over-controls (realised FDR 0.011) and discards 7
  MNIST flags for no benefit, so BH is retained. Scope: this covers POSITIVE
  dependence, not arbitrary dependence.
- AAAI FORMAT (corrected understanding): the real limit is 7 pages of technical
  content with references SEPARATE/unlimited -- not "8 including references".
  main.pdf is currently 9 pages (~8 technical + ~1 references), i.e. about one
  page OVER on technical content. Also: the AAAI kit states it may not be
  modified for any reason. The fallback preamble here tightens geometry
  (top=0.6in, linespread 0.97) to mimic AAAI density; that tightening MUST be
  removed when the official kit is installed, and doing so will COST pages.
  Download the kit only from https://aaai.org/authorkit26/ -- do not use an
  unofficial mirror, since a modified .sty triggers rejection.

- EXPLAINER-BUDGET SWEEP (reviewer Tier 2.4) -- results/capgain_matched.json.
  At the PAPER'S EXACT config (K=10, 25 instances/client), raising KernelSHAP's
  budget 20x (m=100 -> 2000) changes NO verdict (Jaccard 1.0). capital-gain stays
  unflagged (I2=0.010; p_adj 0.325 -> 0.301). This refutes the objection that
  m=100 was chosen to inflate explainer noise. NOTE: a reduced sweep at K=8 with
  20 instances (results/m_sweep.json) gave Jaccard 0.62 across m -- that is the
  small-K power effect, not budget sensitivity, and must not be conflated.
- IG ASSUMPTION 1 (reviewer Tier 2.2) -- results/ig_variance_scaling.json.
  Integrated Gradients' explainer variance scales as 1/m in the number of random
  baselines: log-log slope -0.94 (predicted -1.00), corr(Var, 1/m)=0.999 over a
  32x range. Assumption 1's 1/m term is therefore verified for a SECOND explainer
  family with a different noise mechanism, not just KernelSHAP.

## 5. Anonymity

Prepared for double-blind review. Ship as a stripped zip or via Anonymous
GitHub; do not attach a named repository link before acceptance.
