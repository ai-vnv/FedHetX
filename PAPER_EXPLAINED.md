# The Paper, Explained in Plain English

**What this file is.** A study guide. It teaches you what your paper says, one
section at a time, in simple language, so you can understand every claim well
enough to defend it out loud. It is deliberately NOT written like paper prose —
do not copy sentences from here into `main.tex`. Read a part, understand it,
close it, then write that section from `REWRITE_WORKSHEET.md` in your own words.

---

## The one-paragraph version of the whole paper

In federated learning, many hospitals (or banks, or phones — "clients") share
one model without sharing their data. When each client asks "why does the model
predict what it does?" using an explanation tool like SHAP, each client gets a
different answer. Today's systems average those answers into one global
explanation, silently assuming every disagreement is real. Your paper says:
that disagreement is actually three things mixed together — (1) clients truly
being different, (2) clients having small/finite datasets, and (3) the
explanation tool itself being random. You prove you *cannot* tell these apart
from one explanation per client (Proposition 1), you show a cheap fix — each
client re-runs its explainer a few times — that makes it possible
(Proposition 2), and you package this as a protocol called **FedHetX** that
tells you, per feature, how much disagreement is real signal.

The borrowed idea that makes it work: this is exactly the situation medical
statistics solved decades ago under the name **meta-analysis** — combining many
small studies, each noisy in its own way, and asking "do the studies really
disagree, or is it noise?" You transplant that machinery to federated
explanations.

---

## The characters (every symbol, in words)

| Symbol | Say it | What it means |
|---|---|---|
| K | "clients" | number of clients (hospitals). Your experiments: 5–50. |
| d | "features" | number of input features being explained. |
| φ_k | "phi" | what client k actually reports: its explanation values. |
| θ_k | "theta" | client k's TRUE explanation, if it had infinite data and a perfect explainer. Nobody ever sees this. |
| μ | "mu" | the average of all clients' true explanations — the global truth. |
| T, τ²_j | "tau-squared" | how much the TRUE explanations genuinely differ across clients, for feature j. **This is the thing you want to measure.** |
| ε (epsilon) | "data noise" | error from a client having only n_k samples instead of infinite. Shrinks like 1/n_k. |
| ξ (xi) | "explainer noise" | error from the explainer's internal randomness (SHAP samples random coalitions). Shrinks like 1/m_k, where m is the explainer's budget. |
| v_k | "local variance" | the total noise variance sitting on top of client k's report. |
| I²_j | "I-squared" | the fraction of observed disagreement that is real: τ²/(τ² + average noise). 0 = all noise, 1 = all signal. Borrowed directly from meta-analysis. |
| R | "reseeds" | how many times a client re-runs the explainer on the SAME data with different random seeds. Isolates explainer noise. |
| B | "bootstraps" | how many times a client re-runs the explainer on RESAMPLED versions of its data. Captures data noise + explainer noise together. |

The key trick in one line: **same data, new seeds → only ξ moves. Resampled
data, new seeds → ε and ξ both move. Subtract the two variances → you get ε
alone.** That subtraction is the heart of the whole paper.

---

## Section 1 — Introduction (what it must convince the reader of)

Three steps, in order:

1. **Federated explanations disagree, and current practice averages the
   disagreement away.** Note carefully: no published system reports cross-client
   dispersion as a heterogeneity statistic — the "naive baseline" in your paper
   is your own construction of what current practice implies. The paper says
   this honestly. Never claim someone else published it.
2. **The disagreement is a mixture of signal and two noises**, so averaging is
   not just lossy — it can be actively misleading. A client with 200 samples
   disagreeing with a client with 6,000 samples tells you almost nothing.
3. **This is structurally a meta-analysis problem**, which means 50 years of
   statistics can be imported instead of invented. That reframing IS the paper's
   main idea.

## Section 2 — Related work (the honest positioning)

- Krishna et al. 2022 studied disagreement across explanation *methods* (LIME
  vs SHAP). Your paper is about disagreement across *clients* using ONE method.
  Different axis.
- Recent federated-XAI work *describes* cross-client structure but never asks
  "which part of this is noise?" That question is your gap.
- Meta-analysis: DerSimonian–Laird (1986) is the classic heterogeneity
  estimator; REML is the modern default; Knapp–Hartung fixes small-sample
  intervals; I² (Higgins & Thompson) is the standard "how much is real"
  statistic. You use all of these — you did not invent them, and the paper
  must not pretend you did. What is new is the *transplant* and the parts that
  have no classical analogue (see Prop 3 below).

## Section 3 — The generative model (Definition 1)

Three stacked layers, like an onion:

```
θ_k  =  μ  + η_k          η_k ~ noise with variance T        (real differences)
φ̄_k  =  θ_k + ε_k          ε_k ~ noise with variance Σ_k/n_k  (finite data)
φ_k  =  φ̄_k + ξ_k          ξ_k ~ noise with variance Ω_k/m_k  (random explainer)
```

Why 1/n and 1/m? Because both the data estimate and the explainer estimate are
*averages* (over samples, over sampled coalitions), and averages of independent
things have variance that shrinks like 1/(number of things). That is Assumption
1 (a central-limit-theorem assumption). It is *verified* for KernelSHAP (via
Covert & Lee's analysis) and *checked empirically* for Integrated Gradients
(your experiment found variance ∝ 1/m with slope −0.94 vs −1 predicted).

**Defend-it question you must be able to answer:** "Why isn't I² alone enough?"
Answer: I² is scale-free. A feature whose attribution is nearly zero everywhere
can still have I² ≈ 1 because its tiny wiggles are consistent. The MNIST
experiment showed exactly this (9 of 25 flags on negligible regions), which is
why the protocol has a magnitude gate g.

## Section 4 — The two propositions (plain words)

**Proposition 1 (the impossibility).** If the server only sees one explanation
per client, the data likelihood depends on T and V_k only through their SUM
Σ_k = T + V_k. Any way of splitting that sum — "all signal", "all noise",
anything between — produces literally identical data distributions. So no
method, however clever, can recover the split. It is not hard; it is
*impossible*. (The escape hatch of using higher moments dies by Berry–Esseen:
as n_k grows, everything becomes Gaussian and higher moments carry no
information.)

**Proposition 2 (the fix).** Replication changes what the server sees:
- R re-seeded runs on fixed data: spread across them estimates explainer noise
  Ω/m. Unbiased, standard sample-variance argument.
- B bootstrap runs: spread estimates ε + ξ together, i.e. Σ/n + Ω/m.
- Difference of the two → Σ/n alone. Now every piece of V_k is known, and
  τ² becomes estimable by standard random-effects machinery as K grows.

**Proposition 3 (the caveat — labelled INFORMAL in the paper).** R and B are
finite, so the estimated v̂_k are themselves noisy, and that noise leaks a bias
of order 1/min(R,B) into τ̂². This is a *rate*, not a theorem — constants are
open. The experiment confirms the rate empirically (bias × min(R,B) ≈ constant).
Never call it a theorem.

**⚠️ Your job before writing Section 4:** re-derive Props 1–2 by hand. They were
machine-written and no human has checked them. If a step doesn't follow, that
is a finding, not a typo.

## Section 5 — The FedHetX protocol (Algorithm 1)

Client side: run explainer R times reseeded, B times bootstrapped; send the mean
explanation, the estimated variance, and n_k — that's 2d+1 numbers instead of d
(measured overhead: 2.05×, server cost 52 ms/round).
Server side, per feature: REML estimate of τ²; Knapp–Hartung interval for μ;
Q-profile interval for τ²; Cochran's Q p-value → Benjamini–Hochberg across
features → flags; then two guards: a **magnitude gate** (ignore features whose
attributions are negligibly small) and a **stability rule** (only trust flags
that recur across seeds).

Why REML and not the classic DL? Small K. With K=5 clients, DL collapses τ̂² to
exactly zero in 16.3% of runs — reporting "no heterogeneity" precisely when the
audit matters. REML + KH is the standard small-sample remedy (your Q2 shows KH
lifts μ-interval coverage from 85.8% to 91.3% at K=5).

## Section 6 — Results (what each headline number means)

- **Q1 (can it recover planted τ²?):** naive dispersion overestimates by +0.152
  (it counts noise as signal — that's the paper's villain in one number).
  FedHetX-REML: bias +0.007, detection AUROC 0.88 vs naive 0.65; oracle (knows
  true noise) 0.92, so FedHetX is close to the ceiling. Honesty note: the
  *paired* test says REML's RMSE edge over DL is real but its bias edge is not —
  claim only the RMSE edge.
- **Q2 (small K):** the truncation and coverage numbers above.
- **Adult (real data, flagship anecdote):** split by occupation into K=10
  clients; inject a known shift into two features for half the clients.
  `capital-gain` has the 2nd-highest naive dispersion — old practice would call
  it heterogeneous — but I² = 0.010: its disagreement is almost pure
  finite-sample noise. Correctly not flagged. Both injected features are caught.
- **MNIST + FedAvg + Integrated Gradients:** genuinely federated training, a
  different explainer family, image data. Injected region recovered at I² = 0.89,
  p ≈ 8×10⁻¹⁸. Also exposes the scale-free pathology → magnitude gate fixes it
  (9 spurious flags → 0, injected kept, threshold not knife-edged).
- **Stability:** raw flag agreement across seeds Jaccard 0.62; the stability
  rule lifts it to 0.83. Say "mitigates", never "solves".

## Section 7 — Limitations (know these cold; reviewers will ask)

1. **The load-bearing assumption is ε ⊥ ξ** (data noise independent of
   explainer noise). If they correlate at ρ = 0.9, detection collapses to the
   naive baseline (AUROC 0.88 → 0.64). Your measurement of KernelSHAP itself:
   originally B=14 (underpowered, |r|=0.21 ≈ null expectation 0.225); **now
   re-run at B=60** (`results/eps_xi_powered.json`): pooled mean |r| = 0.081,
   *below* the 0.104 expected under exact independence, p = 0.79, no feature
   significant. Strong evidence of no violation at the paper's own config.
2. Props 1–2 are classical machinery transplanted; Prop 3 is informal.
3. Scale-free I² needs the magnitude gate; stability rule mitigates only.
4. Cross-silo scope only; no formal privacy analysis of the transmitted
   variances.

## New results since the handoff (all in `results/`, honest summaries)

- **Powered ε–ξ test** (`eps_xi_powered.json`): see above — the paper's biggest
  vulnerability now has real supporting evidence, not an underpowered shrug.
- **Bayesian comparator** (`q1_bayes.json`): a *published* alternative
  (Bayesian random-effects, half-normal prior on τ) run on the exact Q1 setup.
  It is WORSE than FedHetX-REML on bias (+0.023 vs +0.007) and RMSE, slightly
  better on AUROC (0.884 vs 0.878, p=0.002). Kills the "only self-built
  baselines" objection without overclaiming.
- **Power curve** (`power_curve_adult.json`): the Adult audit detects the
  injected shift down to a 1.1× scaling (33/36 cases across seeds and scales).
  Detection is not fragile to effect size.
- **Full-covariance T pilot** (`mv_T_pilot.json`): estimating the full matrix T
  (not just per-feature τ²) works with many clients (K=200 recovers a planted
  heterogeneity correlation of 0.8) but NOT at cross-silo K=20 — which
  *justifies* the paper's per-feature design and makes an honest "future work"
  paragraph. On Adult, the two injected features show heterogeneity correlation
  0.95, as the theory predicts, but K=10 is too small to trust the full matrix.

## Words you might trip on

- **REML** — "restricted maximum likelihood": a way of estimating variance
  components that corrects the bias plain maximum likelihood has when the mean
  is estimated too.
- **Cochran's Q** — the classic test statistic asking "do these studies differ
  more than their known noise allows?"
- **Q-profile / profile likelihood interval** — confidence intervals built by
  scanning τ² values and keeping those consistent with the data.
- **Knapp–Hartung** — a small-sample correction for the interval on the mean μ.
- **Benjamini–Hochberg (BH)** — controls the false discovery rate when testing
  d features at once. Your FDR-under-dependence experiment justifies keeping BH
  over the more conservative BY.
- **KernelSHAP m (nsamples)** — the number of random feature coalitions the
  explainer samples; its Monte-Carlo randomness IS ξ.
- **Bootstrap** — re-sampling your own data with replacement to see how much an
  estimate wobbles from having finite data.

---

*If any paragraph above is unclear, ask — the fastest way to be ready for
reviewers is to interrogate this document until nothing in it surprises you.*
