"""Append the Tier-1.1 / 2.3 findings to PROVENANCE.md (idempotent)."""
import os

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PROVENANCE.md")
s = open(P, encoding="utf-8").read()

MARK = "- MISSPECIFICATION (reviewer Tier 1.1)"
ADD = """- MISSPECIFICATION (reviewer Tier 1.1) -- Definition 1 was deliberately broken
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
      *** The correlation actually induced by our own explainers is UNMEASURED.
      This is the single most important open item: if it is ~0.1 the results
      stand; if it is ~0.6 the flagship Adult experiment is compromised. ***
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
"""

if MARK not in s:
    s = s.replace("## 5. Anonymity", ADD + "\n## 5. Anonymity")
    open(P, "w", encoding="utf-8").write(s)
    print("PROVENANCE.md updated")
else:
    print("PROVENANCE.md already contains the Tier-1.1 block")
