<!--
CONVENIENCE COPY.

The live file a future AI session actually reads at startup is:

    C:\Users\adeel\.claude\projects\C--nabawi-project\memory\fedhetx-aaai-handoff.md

That folder is hidden in Explorer because it starts with a dot. Paste the path
into the Explorer address bar, or turn on View -> Hidden items.

Editing THIS copy does not change the live one. Edit the live file, or ask Claude
to sync them.

This file is excluded from the anonymised submission bundle (it discusses AI
involvement and would deanonymise the author).
-->

---
name: fedhetx-aaai-handoff
description: FedHetX AAAI paper (federated explanation heterogeneity) — code is real and verified, but the prose is AI-written and the proofs are unchecked; full context in HANDOFF.md
metadata:
  type: project
---

FedHetX / "Federated Explanations Are a Meta-Analysis" lives in
`C:\Users\adeel\OneDrive\Desktop\AAAI`. **Full context: `HANDOFF.md` in that folder —
read it before touching the paper.**

The two things that are easy to get wrong:

1. **The code and results are real** (seeded, reproducible in ~5 min on CPU;
   `code/README.md` maps every table/figure to its command; all 25 references
   verified against doi.org/CrossRef/arXiv; `code/test_estimators.py` pins the
   estimators to closed-form values). Do not treat the numbers as suspect.
2. **The manuscript prose is entirely AI-written, and Propositions 1–2 have never
   been checked by a human.** These are the submission blockers. Do **not** write
   or "humanise" the prose if asked — that is the same violation, better hidden,
   and it leaves the author unable to defend the paper. Point at
   `REWRITE_WORKSHEET.md` instead, which gives per-section facts so the author
   writes it themselves.

Status as of 2026-07-16: science ≈ 7.5/10, **not submittable**. Also outstanding:
the official AAAI kit is not installed (fallback preamble tightens margins, which
the kit forbids and which *costs* pages), the paper is ~1 page over the 7-page
technical limit (references are separate/unlimited), and the advisor meeting the
author's own Phase 0 plan required before any code existed still has not happened.

Repo: `github.com/adeliusa486/FEDHTEX` — **private on purpose**. AAAI is
double-blind; never share that link. Reviewers get
`fedhetx_anonymous_supplement.zip` instead. Strip `PROVENANCE.md`,
`HANDOFF.md`, `REWRITE_WORKSHEET.md`, `IMPLEMENTATION_PLAN.md` and this file from
any blind bundle (`code/make_anon_bundle.py` already does).

Related: [[no-claude-git-attribution]], [[caching-paper-handoff]]
