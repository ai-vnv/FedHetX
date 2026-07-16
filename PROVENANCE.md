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

## 5. Anonymity

Prepared for double-blind review. Ship as a stripped zip or via Anonymous
GitHub; do not attach a named repository link before acceptance.
