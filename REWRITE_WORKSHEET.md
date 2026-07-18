# Rewrite worksheet — the paper, as facts you must re-express

**Why this file exists.** Every sentence currently in `main.tex` was written by an
AI. AAAI prohibits that, and more importantly you cannot defend prose you did not
write. The remedy is not editing the existing text — reading it and lightly
rewording it will leave its structure, its rhythm, and its unearned confidence
intact. The remedy is to write each section from the facts, on a blank page.

**How to use this.** For each section below you get: (1) the single claim it must
establish, (2) the facts/numbers it may use — all traceable to `results/`, (3)
what you must *not* claim. Close `main.tex`. Write the section from this sheet in
your own words. Then open `main.tex` and merge anything you genuinely missed.

**The test for every sentence you write:** could you defend it out loud, to a
reviewer, without notes? If not, you do not yet understand it — that is what this
process is for, and it is the point of doing it rather than a cost of it.

---

## Order of attack

Hardest first, while you are fresh: **Sec. 4 (proofs) → Sec. 3 (model) →
Introduction → Related Work → Results → Abstract (last).** Budget ~1.5–2 weeks of
real writing. Do not compress it.

---

## Section 3 — Problem setup and generative model

**Must establish:** client explanations decompose into three sources, and the
estimand is the between-client component.

**Facts available:**
- Three sources: true heterogeneity `T`; finite-sample noise `Σ_k/n_k`; explainer
  noise `Ω_k/m_k`.
- Estimand: `τ²_j = T_jj`, and `I²_j = τ²_j / (τ²_j + v̄_j)`.
- Assumption 1 (CLT / averaging form) is what buys the `1/n_k`, `1/m_k` scalings.

**Do not claim:** that the model is verified for every explainer. It is motivated
for KernelSHAP via Covert & Lee; for Integrated Gradients it is asserted, not shown.

**Defend-it check:** why is `I²` alone insufficient without `τ²` and magnitude?
(Answer lives in the MNIST result.)

---

## Section 4 — Identifiability

**Must establish:** the split is impossible from one explanation per client, and
replication fixes it.

**Facts available:**
- Prop 1: likelihood depends on `(T, V_k)` only through `Σ_k = T + V_k`; the
  identified set contains both `0` and the true `T`; Berry–Esseen kills the
  higher-cumulant escape.
- Prop 2: seeds isolate `Ω/m`; bootstraps isolate `Σ/n + Ω/m`; difference identifies
  the rest.
- Prop 3: **informal**. A rate, not a bound. Constants open.

**Do not claim:** Prop 3 is a theorem. Do not claim bootstrap failure — we tested
it (ratio 1.072 ± 0.040 for null features) and found none.

**⚠️ Before you write this section:** re-derive Props 1–2 by hand yourself. They
were machine-written and have never been checked. If a step does not follow, that
is a finding, not a typo.

---

## Introduction

**Must establish:** aggregation-only federated XAI cannot measure heterogeneity
even in principle; FL is structurally a meta-analysis; that framing is the paper.

**Do not claim:** that any published system reports cross-client dispersion as a
heterogeneity statistic. A real search found none — the naive baseline is *our
construct*, and the paper says so. Keep it saying so.

---

## Related work

**Must establish:** disagreement has been studied across *methods* (Krishna et al.
2022), not across *clients*; recent cross-client interpretability (Tursucular et
al. 2026) *describes* structure but never asks which part is noise.

**Do not claim:** that the trustworthy-FL survey (Rodríguez-Barroso et al. 2026)
names consistent cross-client explanations as an open problem. It does not — this
was checked.

**Still yours:** 1–2 more verified 2023–26 federated-XAI citations, and a named
citation for the aggregation practice if one genuinely exists.

---

## Results

**Must establish, in order:** validity → small-K → real data → pathologies + fixes.

**Facts available (all in `results/`):**
- Q1: naive bias +0.152±.003, AUROC 0.65; FedHetX-REML +0.007±.001, AUROC 0.88;
  oracle +0.001, 0.92. Paired test: REML's **RMSE** edge is real (t=−3.5); its
  **bias** edge is not (t=−0.4).
- Q2: DL truncates τ̂²→0 in 16.3% of K=5 federations; KH lifts μ-coverage 85.8→91.3%.
- ~~Adult: `capital-gain` 2nd-highest naive dispersion, I²=0.010, not flagged.~~
  **RETRACTED 2026-07-18 — do NOT write this claim.** The I²=0.010 is the low tail
  of a seed distribution (15 seeds at R=5,B=10: mean 0.35, range 0.04–0.78, flagged
  7/15; `results/stability_sweep.json`), AND the raw data shows capital-gain is
  genuinely heterogeneous across occupations (mean 217→2,746, 12.6×; frac-nonzero
  3.5%→13.5%; KW p≈2e-150), so the true τ² is very likely > 0 and the unflagged
  runs are FALSE NEGATIVES. The honest facts to write instead: (a) the audit's
  per-feature verdicts at K=10, small B are unstable on sparse features — report
  distributions over seeds, not single runs; (b) the injected feature
  `hours-per-week` itself is missed on 2/15 seeds (I² range 0.155–0.925) — a
  stronger small-K power caveat than the current draft makes; (c) `education-num`
  (injected) is the robust success: 15/15, I² 0.946–0.980; (d) see
  `results/capgain_oracle.json` and `results/noise_probe.json` (in flight
  2026-07-18) for the population-level check and the constructed-null probe.
- MNIST/FedAvg/IG: injected region I²=0.89, p=7.9e-18, rank 1/49. But 9/25 flags
  land on negligible-magnitude regions → magnitude gate fixes it (9→0 at g=0.05).
- Stability: Jaccard 0.62 raw → 0.83 with the rule. **Mitigated, not cured.**
- Truncation: 42% firing at ρ=0.98; **0%** for capital-gain.
- **Misspecification: correlated ε–ξ drives AUROC 0.88→0.64 — i.e. down to the
  naive baseline. This is the paper's most serious vulnerability.**

**Do not claim:** that the stability rule solves instability, or that the tool is
audit-grade without the magnitude gate.

---

## Limitations

**Must contain, honestly:**
- Props 1–2 are classical machinery transplanted; Prop 3 is informal.
- ε–ξ independence is the load-bearing assumption and the method collapses toward
  naive when it fails. See `results/eps_xi_correlation.json` for what our own
  explainer actually does.
- Scope: cross-silo only. Two tabular benchmarks + one image benchmark.
- No formal privacy claim; transmitted variances are extra statistics.
- The `R+B` extra explainer runs are cheap on tabular data and expensive on large
  models.

---

## Abstract — write this LAST

Only after everything else is written and you believe each number.

**Do not** lead with the naive-baseline comparison (a self-built baseline is a
weak headline). Lead with the impossibility result and near-oracle recovery.

---

## Before you submit — the things no rewrite fixes

1. Proofs verified by you + your advisor.
2. Official AAAI kit from https://aaai.org/authorkit26/ (never a mirror; a modified
   .sty is a rejection). **The real limit is 7 pages technical, references
   separate/unlimited** — the current draft is ~1 page over, and the fallback
   preamble's tightened geometry must be removed, which costs pages.
3. Tell your advisor how much of this an AI produced. That conversation was
   required by your own Phase 0 plan before any code existed and has not happened.
