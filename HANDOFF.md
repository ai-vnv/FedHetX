# HANDOFF — FedHetX / AAAI paper

**Read this first if you are a new AI session or a collaborator.**
Location: `C:\Users\adeel\OneDrive\Desktop\AAAI`
Last updated: 2026-07-16.

---

## ⚠️ READ BEFORE YOU DO ANYTHING

**1. Do NOT write or rewrite the manuscript prose.** Every sentence in `main.tex`
is already AI-generated. AAAI prohibits LLM-generated text. Writing more — or
"humanising"/paraphrasing what is there — does not fix it; it makes the same
violation harder to see and leaves the author unable to defend the paper. The
only remedy is the author rewriting it from `REWRITE_WORKSHEET.md`. If asked to
do this, decline and point at that worksheet.

**2. Do NOT trust the propositions.** Propositions 1–2 were machine-written and
have never been checked by a human. Treat them as unverified.

**3. Do NOT create a public GitHub repo.** AAAI is double-blind; a named repo
linked to the paper risks desk rejection. The repo is committed locally only, on
purpose. Ship an anonymised zip instead. Also: `PROVENANCE.md` must be **stripped
from the submission bundle** (it discusses authorship).

**4. The numbers are real — verify rather than assume.** `code/README.md` maps
every table and figure to the command that makes it. Seeds are fixed; re-running
reproduces the values. If a number looks convenient, re-run it.

**6. ✅ I² DOES TRACK TRUE HETEROGENEITY ON REAL DATA — earlier negative RETRACTED
(resolved 2026-07-18).** An in-session claim that "I² fails on real data" was MY
METRIC ERROR: it compared I² (a signal *fraction*, τ²/(τ²+v̄)) against the θ-spread
(a *magnitude*), which naive dispersion trivially tracks. The correct target is the
true **oracle I²** = τ²_true/(τ²_true+v̄_true), built with a large-bootstrap estimate
of the true within-site variance (`code/oracle_i2.py`, `results/oracle_i2_adult.json`).
Fair result (Adult, K=10, no injection, 4 seeds): **FedHetX I² tracks oracle I² at
Spearman +0.77 ± 0.05, vs naive +0.28 ± 0.10** (mean |I² error| 0.13). The method's
core claim IS supported on real data. `capital-gain`'s true oracle I² = 0.39
(BORDERLINE) — so it is neither the paper's "≈0, correctly not flagged" nor the
earlier "false negative"; both framings used the wrong metric. NOTE: the Heart (K=4)
`heart_natural.json` / Adult `adult_natural.json` negatives used the flawed magnitude
metric — treat them as SUPERSEDED by oracle_i2_adult.json; redo Heart with the fair
metric before any use.

**5. ⚠️ THE `capital-gain` FLAGSHIP ANECDOTE IS A SEED ARTIFACT — AND LIKELY
INVERTED (found 2026-07-18).** The paper's one real-data utility demonstration —
`capital-gain` "correctly" getting Î²=0.01 and not being flagged — holds **only on
seed 0**. Across seeds Î² ∈ [0.009, 0.779]; flagged 2/5 at the paper's R=3,B=6,
3/5 at the recommended R=5,B=10, and **7/15 in the 15-seed sweep (mean Î²=0.35)**.
seed-0/R3B6 reproduces the paper's 0.010 exactly, so the harness is correct — the
number is the low tail of a distribution. Worse: **capital-gain IS genuinely heterogeneous — confirmed at the population
level** (`results/capgain_oracle.json`): raw data mean 217→2,746 (12.6×),
frac-nonzero 3.5%→13.5% (KW p≈2e-150); in explanation space θ_k spans
0.045→0.109 (2.4×) with SNR 264× over explainer noise and R²=0.915 on each
occupation's capital-gain prevalence. True τ² ≈ 4.4e-4 > 0; at the audit's
25-instance budget the true I² ≈ 0.17 (moderate). So the paper's celebrated
unflagged verdict (Î²=0.01, "almost entirely finite-sample noise") is a **false
negative**, the naive #2 ranking was partly right, and the 15-seed mean Î²=0.35
with swings [0.04,0.78] is the estimator oscillating around a moderate truth it
cannot resolve at K=10 with noisy v̂. Also: the *injected* feature `hours-per-week` is itself missed
on 2/15 seeds (Î² range 0.155–0.925), so "both injected features are recovered" is
seed-dependent too; `education-num` is the one robust success (15/15).
Evidence: `results/cg_sweep.json`, `results/stability_sweep.json`,
`results/capgain_oracle.json` (population-level θ_k check),
`results/noise_probe.json` (constructed τ²=0 probe; specificity held on seed 0).
A warning comment now sits above the §7.3 paragraph in `main.tex`, and the
`REWRITE_WORKSHEET.md` Results block has a RETRACTED entry with the honest facts
to write instead. Do NOT restate the seed-0 value as "correct."

---

## What this paper is

Federated learning yields one explanation per client; those explanations
disagree. Current federated-XAI averages the disagreement away, assuming it is
all genuine heterogeneity. It is not — it is (i) true heterogeneity, (ii)
finite-sample noise, (iii) explainer noise. The paper formalises this as a
random-effects meta-analysis, proves the split is **unidentifiable from one
explanation per client** (Prop 1), shows a replication protocol restores
identifiability (Prop 2), and gives an informal finite-replication bias rate
(Prop 3). Protocol = FedHetX (Algorithm 1).

---

## STATUS

| item | state |
|---|---|
| Code / experiments | ✅ real, seeded, reproducible (~5 min, CPU, no GPU) |
| References (25) | ✅ all verified vs doi.org / CrossRef / arXiv; 0 fabricated |
| Figures / tables / labels / refs | ✅ audited clean (`code/audit_tex.py`) |
| **Manuscript prose** | ❌ **AI-written — SUBMISSION BLOCKER** |
| **Prop 1–2 statements corrected** | ⚠️ statements/proofs fixed 2026-07-18 (Gaussian hyp., outer-bound interval, explicit Assumption 2(c), K,R,B limit); **still need human sign-off** |
| **`capital-gain` anecdote** | ❌ **seed artifact — SUBMISSION BLOCKER (found 2026-07-18)** |
| **AAAI kit + 7-page limit** | ❌ ~1 page over; kit not installed |
| Advisor meeting | ❌ never happened (was required at Phase 0) |
| **Science rating** | **7.5/10 → revise down until `capital-gain` is resolved** |
| **Submittable** | **NO** |

---

## KEY RESULTS (all in `results/`)

- **Q1 recovery:** naive bias +0.152±.003, AUROC 0.65; FedHetX-REML +0.007±.001,
  AUROC 0.88; oracle +0.001, 0.92. *Paired* test: REML's **RMSE** edge is real
  (t=−3.5); its **bias** edge is NOT (t=−0.4). Claim only RMSE.
- **Q2 small-K:** DL truncates τ̂²→0 in **16.3%** of K=5 federations; Knapp–Hartung
  lifts μ-coverage 85.8% → 91.3%.
- **Prop 3 rate:** |bias|·min(R,B) ≈ 0.015, constant → confirms O(1/min(R,B)).
- **Adult (KernelSHAP, K=10):** `capital-gain` has 2nd-highest naive dispersion
  but I²=0.010 → correctly not flagged. *The flagship anecdote.*
- **MNIST + real FedAvg + Integrated Gradients:** injected region I²=0.89,
  p=7.9e-18, rank 1/49. Model acc 0.927.
- **Genuine FedAvg (Adult):** acc 0.81; injected features recovered 5/5 seeds.
- **credit-g (K=6):** underpowered, strongest injected feature p_adj=0.08.
  Reported honestly, not hidden.
- **Communication:** 2d+1 vs d floats (2.05×); server 52 ms/round.

## RESULTS THAT DEFEND AGAINST REVIEWERS (already run — don't redo)

- **Bootstrap validity (Hole 2):** tested at M=B=100 × 3 seeds. Ratio
  **1.072±0.040** for null features, 0.985±0.058 for signal. **No failure.**
  ⚠️ An early single-cell value of **0.71 in `hole2.json` was Monte-Carlo noise**
  and did NOT replicate — **do not cite it as kink evidence.**
- **Truncation:** fires 0–2% at ρ=0.1 but **42% at ρ=0.98** (v̂ inflated 2.3×,
  τ̂² biased down). On Adult it fires for one feature (`sex`), flips no verdict.
  **`capital-gain` has ρ≈0** → the anecdote is NOT a truncation artifact.
- **Explainer budget:** at the paper's config, m=100→2000 (20×) changes **no
  verdict** (Jaccard 1.0). Refutes "m=100 was chosen to inflate explainer noise."
  ⚠️ A reduced K=8 sweep gave Jaccard 0.62 — that is the **small-K power effect**,
  not budget sensitivity. Do not conflate.
- **FDR under dependence:** BH realised FDR **0.038** at feature correlation 0.7
  (equicorrelation is PRDS → BH valid). BY over-controls (0.011) and drops 7
  MNIST flags. **Keep BH.**
- **IG Assumption 1:** Var scales as 1/m — log-log slope **−0.94** (predicted −1),
  corr 0.999. Verified for a 2nd explainer family.
- **ε–ξ independence (POWERED, 2026-07-16):** rerun at **B=60** with permutation
  inference (`eps_xi_powered.json`): pooled mean |r| = **0.081**, *below* the
  0.104 expected under exact independence (p=0.79); no feature significant
  (min p_BH = 0.80). Supersedes the underpowered B=14 run. The paper's
  Limitations paragraph still cites the B=14 numbers — update it during the
  rewrite.

## ACCURACY REPORTING — audited 2026-07-16

All three reported model accuracies were computed **in-sample** (fit and scored
on the same data). Audited against honest 80/20 held-out re-fits:

| model | in-sample | held-out | paper says | verdict |
|---|---|---|---|---|
| Adult HistGB | 0.8658 | **0.8614** | "test accuracy 0.86" | number OK, label was false — **fixed**: `real_data_experiment.py` now computes `acc_heldout`, so the claim is code-backed. Per-feature results verified bit-identical. |
| MNIST FedAvg-MLP | 0.9274 | 0.9297 | "accuracy 0.927" | safe (held-out is *higher*; no overfit) |
| Adult FedAvg-LogReg | 0.8101 | 0.8100 | "accuracy 0.81" | safe (gap 0.0001) |

`adult_real.json` config now carries `acc_insample` and `acc_heldout` separately
instead of a single ambiguous `acc`.

## PROPOSITION 1 — OPEN ISSUES FOUND 2026-07-16 (needs a human mathematician)

A step-by-step read of Prop 1 turned up three problems. The core argument
(Gaussian case) is sound; the packaging around it is not.

1. **Statement/proof mismatch (MAIN PAPER, Sec. 4).** The statement requires
   `0 ⪯ T′ ⪯ T + V` "where V is the common part of the within-client
   covariances". **`V` is never defined anywhere in the paper**, and PSD
   matrices are only *partially* ordered, so a "common part" need not exist.
   The proof actually establishes `I = {T′ ⪰ 0 : T′ ⪯ Σ_k ∀k}`, which is
   well-defined. Statement should likely be restated in the proof's own terms.
   ⚠️ Beware the tempting fix "V_k′=0 for the smallest-variance client" — that
   reintroduces the same partial-order flaw (a PSD minimum need not exist).

2. **The proof assumes more than Definition 1 gives (THE REAL GAP).**
   Definition 1 says `η_k ∼ (0,T)` — distribution-free. Prop 1's proof opens
   "Under Definition 1 **with Gaussian level noise**". Gaussianity of η is
   assumed, not given.

   *Precise scope (re-derived 2026-07-17; an earlier version of this note said
   "the headline claim is false" — that was too strong):*
   - **Non-identifiability of T SURVIVES without Gaussian η.** Take
     `Δ = c·I`, `c = min_k λ_min(V_k) > 0`; then `Δ ⪯ V_k ∀k` and
     `η + N(0,Δ) + N(0,V_k−Δ) =ᵈ η + N(0,V_k)`, so `(T+Δ, {V_k−Δ})` induces the
     identical law. T is never point-identified. (The swap stays inside
     Definition 1: any `V_k′ ⪰ 0` is reachable, since `{A/n_k + B/m_k : A,B ⪰ 0}`
     is the whole PSD cone.)
   - **What DOES fail is the corollary** "cannot distinguish τ²_j=0 from
     V_k=0". Under non-Gaussian η, a T′=0 model makes φ_k exactly Gaussian
     while the truth is not, so `τ²_j = 0` is **refutable in principle**. Note
     the shift only moves T *upward* (T+Δ ⪰ T), so it cannot reach 0.

   Decision needed: (a) add Gaussianity to Def. 1 / Prop 1's hypotheses, or
   (b) keep the general model and split Prop 1 — Gaussian case gets the full
   identified set `I` (containing T and 0); general case keeps
   non-identifiability via the upward shift while conceding τ²=0 is refutable.
   Practically (b) costs nothing: refuting τ²=0 needs cumulants of order ≥3
   estimated across clients, hopeless at cross-silo K — but that argument must
   be *made*, not assumed.

3. **Interval claim is an outer bound stated as exact (SUPPLEMENT) — now with a
   verified counterexample.** The proof says "τ²_j is *only* constrained to
   `[0, min_k (Σ_k)_jj]`", implying every point is attainable. **False for d>1.**
   `T′ ⪯ Σ_k` is a *matrix* constraint; off-diagonals bind across clients.

   Counterexample (d=2, K=2), computed 2026-07-17:
   ```
   Σ₁ = [1.00  0.99; 0.99  1.00]   Σ₂ = [1.01 -0.99; -0.99  1.01]   (both PSD)
   outer bound  min_k (Σ_k)₁₁              = 1.0000
   true max T′₁₁ over I                    = 0.028937   <-- 35x smaller
   witness T′ = [0.028937 0.005001; 0.005001 0.000864]  (all 3 mins ~ 0)
   hand-checkable witness at a=0.0286: T′ = [0.0286 0.005; 0.005 0.000875]
     det(T′)=+2.5e-8, det(Σ₁−T′)=+3.25e-4, det(Σ₂−T′)=+3.30e-4  -> all PSD
   ```
   Mechanism: forcing T′₁₁ → (Σ₁)₁₁ makes Σ₁−T′ have a zero diagonal entry, so
   PSD-ness zeroes its whole first row/column, pinning T′₁₂ = 0.99 — which then
   violates T′ ⪯ Σ₂ (off-diagonal −0.99). Scalars being totally ordered makes
   the interval's *endpoint* well-defined, not its interior *attainable*.

   Fix: report the interval as an **outer bound** only. Exact per-feature bounds
   need an SDP over `I`. Fig. 2 is d=1, where interval = identified set, so it
   is unaffected. Impossibility itself survives (T and 0 are both in `I`).

   ⚠️ **Verification record — state exactly what ran, nothing more.**
   The feasible region here is razor-thin (min eigenvalues ~1e-4), so coarse
   methods silently under-report the maximum. History, kept as a warning:
   - coarse grid → 0.0184. **Wrong** (grid too coarse).
   - bisection w/ 400x400 inner scan → 0.0225, "witness verified". **Wrong** —
     the witness proved *feasibility*, not *optimality*; the scan missed the
     thin feasible region above it. Feasibility witnesses never prove a max.
   - SLSQP, 400 random starts → **0.028937** (witness: all three min-eigs ~0).
   - independent bisection w/ analytic c-range → 0.028917. Agrees.
   - hand-checkable witness at a=0.0286 (three 2x2 determinants, above).
   **Settled: 0.028937.** No `cvxpy`/SDP solver is installed in this
   environment, so any claim of "verified by SDP" or "two independent solvers
   agreeing" describes something that did not run here — do not repeat such a
   claim in the manuscript. The qualitative finding (outer bound, ~35x gap) is
   robust across every method above.

**Berry–Esseen note.** The proof's final paragraph closes the higher-moment
escape by arguing φ_k is an average of n_k i.i.d. contributions. But
`φ_k = μ + η_k + ε_k + ξ_k` — only ε and ξ are averages. η is NOT, and it is
exactly what carries the surviving cumulants (Gaussians have none above order
2). The argument sterilises the wrong terms. A Gaussian-shift argument
(η′ = η+G, V_k′ = V_k−Δ) is valid but only shifts T *upward*, so it does not
rescue the τ²=0 claim either. **Do not accept an AI-written repair of this
without a human check — one was attempted this session and contained a subtle
error (see item 2).**

## ALGORITHM 1 PSEUDOCODE BUG — FOUND & FIXED 2026-07-17

`main.tex` Algorithm 1 printed `v̂_{k,j} ← max(û_{k,j}, ω̂_{k,j}/R)`. That
estimates **σ + ω**, contradicting BOTH Prop 2(ii) (which derives
`v_k = σ_k + ω_k/R`) AND the released code:
  `run_experiments.py:58`      samp_hat = max(0, total_hat - omega_hat)
                               vhat_k   = samp_hat + omega_hat/R
  `real_data_experiment.py:134` same
Divergence measured at up to **4×** on realistic (û, ω̂, R). Anyone
implementing FedHetX from the paper would have built the wrong estimator.

**Results are unaffected** — the code was always correct; only the printed line
was wrong. Fixed to `max(û − ω̂, 0) + ω̂/R`, matching code and proof.
Verification: pseudocode vs. implementation diffed numerically on 8 random
(û, ω̂, R) triples; algebra confirmed for the û ≥ ω̂ branch.

## OPEN: 3× vs 4× FRAMING (author must pick one)

Abstract says the naive measure "overstates heterogeneity roughly **threefold**".
Arithmetic: true τ²=0.05, naive bias +0.152, so the naive *estimate* ≈ 0.202
= **4.04× the truth**, while the *excess* is 3.04× the truth. Both readings are
arithmetically real. "Overstates threefold" most naturally reads as "reports 3×
the truth" (=0.15), which Table 1 does not support. Pick one framing and grep
for consistency across abstract / intro / results.

## PROP 2 — AUDITED 2026-07-17 (2 defects; needs advisor, like Prop 1)

**Finding 1 — bootstrap consistency is used but never assumed. SAME DEFECT AS
PROP 1 (proof assumes more than the hypotheses grant).**
- Prop 2 states: "Under Definition 1 and Assumption 2: ... (ii) the spread
  across bootstrap replicates estimates the combined local noise..."
- Proof of (ii) uses: "**under bootstrap consistency for the attribution
  functional** the resampling variance satisfies Var*(ε) = σ(1+o_P(1))".
- Assumption 2 says only: "Each client **can** (a) rerun ... R ≥ 2 seeds ...
  (b) rerun ... B ≥ 2 bootstrap resamples." That is a **capability**
  assumption. It contains no consistency hypothesis at all.
- §4 prose asserts "Part (b) ... **presumes** the nonparametric bootstrap is
  consistent". **It does not.** The paper misdescribes its own assumption.

  Fix options for [ADV]: (a) add bootstrap consistency as an explicit
  hypothesis (Assumption 2(c) / 2′) and cite it in Prop 2(ii); or (b) argue it
  already follows from Assumption 1 ("the attribution statistic is an average
  of n_k i.i.d. contributions") — the bootstrap for a **sample mean** is
  classical, and the code computes `np.abs(sv).mean(axis=0)`, i.e. mean|SHAP|,
  which IS a plain average.

  **Evidence for (b), checked in code 2026-07-17:** the KernelSHAP background is
  drawn ONCE from the FULL dataset `X` and the explainer is built BEFORE the
  client loop (`real_data_experiment.py`: bg at char 3866, explainer 3969, loop
  4551). It is global and fixed — it does **not** depend on any client's local
  data. So given fixed f and fixed background, each |φ_i| is a function of
  instance i alone; the bootstrap resamples instances within a client; and
  mean|SHAP| is a sample mean of i.i.d. values, where bootstrap consistency is
  textbook. ⚠️ A parallel AI pass claimed "per-instance SHAP values depend on
  the whole local dataset via the background distribution" — **FALSE for this
  implementation**; do not put that in the advisor email.

  If (b) holds, the §4 worry about "non-Hadamard-differentiable functionals" and
  the "|·| kink" is aimed at the wrong statistic (the kink attaches to |mean φ|,
  not mean|φ|) and should be rewritten or dropped.
  ⚠️ Do not resolve this from an AI pass — it is exactly the class of question
  both Prop 1 and this finding show we get wrong.
  Mitigating: bootstrap validity was tested empirically (`hole2`, ratio
  1.072±0.040, no failure), which is what (b) predicts. The gap is formal.

**Finding 2 — Prop 2(iii) hides its own requirement.**
Statement: "given consistent V̂_k ... consistently estimable **as K → ∞**".
Proof: "preserving consistency **provided R, B → ∞**". The protocol runs
R=3–5, B=6–20, so the claim never applies at the operating point. Prop 3 covers
the finite-(R,B) bias, so the paper is internally honest — but (iii) invites the
reader to think consistency licenses the actual protocol. Fix: state
"as K, R, B → ∞" or cross-reference Prop 3 from the statement. One-line edit;
put it in the same advisor email thread.

**Finding 3 — (i) is clean.** Unbiasedness of ω̂ for any R ≥ 2 is elementary
and correct. No action.

## KNOWN WEAKNESSES (do not paper over)

- Props 1–2 are classical machinery transplanted; Prop 3 is **informal** (a rate,
  constants open). Reviewers may call novelty limited.
- **Correlated ε–ξ is the load-bearing assumption:** AUROC 0.88 → **0.64** at
  ρ=0.9, i.e. down to the naive baseline. Our own explainer shows no evidence of
  triggering it, but this is the paper's real vulnerability.
- **I² and Q are scale-free** → flag negligible-magnitude features (9/25 on
  MNIST). The magnitude gate (g=0.05) fixes it: 9→0, injected retained.
- **Stability rule mitigates but does not cure:** Jaccard 0.62 → **0.83** over two
  disjoint 5-seed groups. One boundary feature still flips. Not a cure.
- Naive baseline is **our construct**, not a published method — a real search
  found none. The paper says so; keep it saying so.
- No formal privacy claim. Scope is **cross-silo only**.

---

## FILES

| file | purpose |
|---|---|
| `main.tex` / `main.pdf` | the paper (9pp; needs to reach 7 technical) |
| `supplementary.tex` / `.pdf` | supplement (4pp) |
| `references.bib` | 25 entries, per-entry verification comments |
| `PROVENANCE.md` | honest status — **strip from blind submission** |
| `REWRITE_WORKSHEET.md` | the author's rewrite guide (facts, not prose) |
| `IMPLEMENTATION_PLAN.md` | phased plan to submission |
| `code/README.md` | artifact → command map |
| `code/*.py` (20) | all experiments |
| `results/*.json` (28) | every number in the paper |

## WHAT'S LEFT

**Author only (nothing an AI can do):**
1. Rewrite the prose from `REWRITE_WORKSHEET.md`.
2. Re-derive Propositions 1–2 by hand.
3. Advisor meeting + AI-involvement disclosure.
4. Install the official AAAI kit (aaai.org/authorkit26 — never a mirror), remove
   the fallback's margin hack (it violates "do not modify" and **costs pages**),
   cut ~1 page to reach 7 technical.
5. Find 1–2 real FL-XAI citations for the aggregation practice, or keep the
   honest "no published method does this" framing.

**AI-legitimate extras — ALL DONE 2026-07-16** (results in `results/`, honest
summaries in `PAPER_EXPLAINED.md`):
- Bayesian hierarchical comparator (`q1_bayes.json`): published method, WORSE
  than REML on bias/RMSE, marginally better AUROC (0.884 vs 0.878, p=0.002).
- Power curve (`power_curve_adult.json`): injected shift detected down to
  1.1× scaling, 33/36 cases. "false_flags" field is a misnomer — see its note.
- Powered ε–ξ test (`eps_xi_powered.json`): see above.
- Full-covariance T pilot (`mv_T_pilot.json`): estimator validated at K=200;
  fails at cross-silo K=20 → justifies the per-feature design. Adult injected
  pair het-corr 0.95 as predicted (suggestive only, K=10).

**Also done 2026-07-16:** figures restyled (fig_style.py; semantic colors,
legends out of data, MNIST single colormap); missing fig_mnist generator
written (make_fig_mnist.py); 6 escape-corruption bugs in main.tex fixed
(TAB/CR bytes eating \texttt, \to, \times, \ref); proofs of Props 1–2 moved
to the supplement (technical content now ends at page 7 under the FALLBACK
preamble — will grow when the official kit replaces it); PAPER_EXPLAINED.md
added (study guide for the author; not manuscript prose).
