# FedHetX — Federated Explanations Are a Meta-Analysis

Research repository for *"Federated Explanations Are a Meta-Analysis: Separating
Signal from Noise in Client Disagreement."*

**Status: working draft — NOT submittable yet.** Read
[`PROVENANCE.md`](PROVENANCE.md) first; it states honestly what is real, what is
weak, and what remains. The two blockers are the prose rewrite and the proof
verification (see [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md), Phase A).

> ⚠️ **Keep this repository private until acceptance.** AAAI review is
> double-blind; a public repository under a named account, linked to the paper,
> breaks anonymity and risks desk rejection. Ship an anonymised zip (or
> Anonymous GitHub) as supplementary material at submission time, and make this
> public only after acceptance.

## The idea in one paragraph

Federated learning yields one explanation per client, and those explanations
disagree. Current federated-XAI pipelines average the disagreement away, which
silently assumes all of it is genuine heterogeneity. It is not: client
explanations vary from (i) true cross-client heterogeneity, (ii) finite-sample
noise in each client's local data, and (iii) algorithmic noise inside the
explainer. Separating these is a variance decomposition, and federated learning
is structurally a meta-analysis — only per-site summaries are observable. We
formalise this, show the split is **unidentifiable** from one point explanation
per client, and restore identifiability with a cheap local replication protocol
(reseed the explainer; bootstrap the local data).

## Layout

| path | contents |
|---|---|
| `main.tex` / `main.pdf` | the paper (8 pages) |
| `supplementary.tex` / `supplementary.pdf` | supplementary material (3 pages) |
| `references.bib` | 25 references — all verified against doi.org / CrossRef / arXiv |
| `code/` | every experiment; see [`code/README.md`](code/README.md) for the artifact→command map |
| `results/` | JSON output of every run (the numbers in the paper) |
| `figs/` | all figures, generated from `results/` |
| `PROVENANCE.md` | honest status: what is real, what is weak, who wrote what |
| `IMPLEMENTATION_PLAN.md` | phased plan to submission |

## Reproducing

```bash
cd code
pip install -r requirements.txt
python run_experiments.py && python deep_experiments.py && \
python real_data_experiment.py && python real_data_general.py && \
python fedavg_experiment.py && python femnist_experiment.py && \
python hole2_bootstrap.py && \
python make_figures.py && python make_figures2.py
```

Seeds are fixed; runs are bit-reproducible. Full suite ≈ 5 minutes, laptop CPU,
no GPU. Adult / German Credit / MNIST are fetched from OpenML on first run.
`code/README.md` maps each paper table and figure to the command that makes it.

## Compiling the paper

`pdflatex → bibtex → pdflatex → pdflatex`. A fallback preamble lets it compile
without the AAAI kit. **For submission** you must install the official author kit
(`aaai*.sty`, `aaai*.bst`) from <https://aaai.org/authorkit/> and re-check the
page budget — the fallback only approximates AAAI's density.

## Headline results (all computed; see `results/`)

- Naive cross-client dispersion overstates heterogeneity ~3x (bias +0.152 on a
  true tau^2 = 0.05) and detects at near chance (AUROC 0.65); FedHetX cuts bias
  to +0.007 and reaches AUROC 0.88, against an oracle's 0.92.
- DerSimonian-Laird truncates real heterogeneity to zero in 16.3% of K=5
  federations; Knapp-Hartung lifts mu-coverage from 85.8% to 91.3%.
- Real data (Adult by occupation): `capital-gain` has the 2nd-highest naive
  dispersion yet I^2 = 0.01 — noise, correctly not flagged.
- Genuinely federated: MNIST + Dirichlet split + FedAvg MLP (acc 0.927) +
  Integrated Gradients recovers the injected region (I^2 = 0.89, p = 7.9e-18).

## Known limitations (not hidden)

Propositions 1-2 are classical machinery transplanted; Proposition 3 is
explicitly **informal**. I^2 and Cochran's Q are scale-free, so they flag
negligible-magnitude features (9/25 flags on MNIST) — read I^2 with tau^2 and
magnitude. The FedAvg audit is stable only where signal is strong (Jaccard 0.62;
instability confined to I^2 <= 0.41). German Credit (K=6) is underpowered. See
`PROVENANCE.md`.

## License / citation

Not yet released. Do not distribute pending submission.
