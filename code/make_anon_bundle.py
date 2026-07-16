"""
Build an ANONYMISED artifact for double-blind submission.

Excludes anything that identifies the author or discusses authorship, ships a
neutral README, and carries NO git history (the commits are authored under a
real name/email).

Output: ../anon/            (a clean tree)
        ../fedhetx_anonymous_supplement.zip
"""
from __future__ import annotations
import os, re, shutil, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "anon")

# Docs that must NOT ship: they discuss authorship, the advisor, or AI involvement.
EXCLUDE_DOCS = {"PROVENANCE.md", "HANDOFF.md", "REWRITE_WORKSHEET.md",
                "IMPLEMENTATION_PLAN.md", "README.md", "AI_SESSION_MEMORY.md",
                "CITATION.cff"}
EXCLUDE_EXT = (".pyc", ".aux", ".log", ".out", ".synctex.gz", ".blg", ".spl",
               ".bak", ".prewrap", ".zip")

# Strings that would deanonymise.
SCRUB = [
    (re.compile(r"C:\\+Users\\+adeel[^\s\"')]*", re.I), "<PATH>"),
    (re.compile(r"/c/Users/adeel[^\s\"')]*", re.I), "<PATH>"),
    (re.compile(r"adel\.iu\.sa486@gmail\.com", re.I), "anonymous@example.org"),
    (re.compile(r"adeliusa486", re.I), "anonymous"),
    (re.compile(r"OneDrive[\\/]Desktop[\\/]AAAI", re.I), "<PROJECT>"),
]

README = """# FedHetX — reproduction package (anonymous)

Artifact for *"Federated Explanations Are a Meta-Analysis: Separating Signal from
Noise in Client Disagreement."* Submitted for double-blind review.

## Setup

```bash
cd code
pip install -r requirements.txt
```

Python 3.11, CPU only, no GPU. The full suite reproduces in about five minutes.
Every entry point sets an explicit seed, so results are reproducible. The Adult,
German Credit and MNIST datasets are fetched from OpenML on first run.

`code/README.md` maps every table and figure in the paper to the exact command
that produces it.

## Full suite

```bash
cd code
python run_experiments.py && python deep_experiments.py && \\
python real_data_experiment.py && python real_data_general.py && \\
python fedavg_experiment.py && python femnist_experiment.py && \\
python hole2_bootstrap.py && python misspecification.py && \\
python fdr_dependence.py && \\
python make_figures.py && python make_figures2.py
```

## Layout

| path | contents |
|---|---|
| `code/` | all experiments; see `code/README.md` for the artifact -> command map |
| `results/` | JSON output of every run (the numbers reported in the paper) |
| `figs/` | all figures, generated from `results/` |
| `main.tex`, `supplementary.tex` | paper sources |
| `references.bib` | references, annotated with per-entry verification status |

## Verification

The estimators are validated against a hand-computed meta-analysis example
(`python code/estimators.py`). Reference metadata was checked against
doi.org / CrossRef / arXiv (`python code/verify_refs.py`).
"""


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)

    copied, scrubbed = 0, 0
    for name in ("main.tex", "main.pdf", "supplementary.tex",
                 "supplementary.pdf", "references.bib"):
        src = os.path.join(ROOT, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUT, name)); copied += 1

    for d in ("code", "results", "figs"):
        for r, _, files in os.walk(os.path.join(ROOT, d)):
            if "__pycache__" in r:
                continue
            for fn in files:
                if fn.endswith(EXCLUDE_EXT) or fn in EXCLUDE_DOCS:
                    continue
                if fn in ("make_anon_bundle.py", "check_anon.py",
                          "fix_wrap.py", "audit_tex.py", "update_prov.py"):
                    continue   # author-side tooling: not part of the artifact
                src = os.path.join(r, fn)
                rel = os.path.relpath(src, ROOT)
                dst = os.path.join(OUT, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst); copied += 1
                if fn.endswith((".py", ".md", ".txt", ".bib", ".tex")):
                    try:
                        t = open(dst, encoding="utf-8").read()
                        o = t
                        for pat, rep in SCRUB:
                            t = pat.sub(rep, t)
                        if t != o:
                            open(dst, "w", encoding="utf-8").write(t); scrubbed += 1
                    except UnicodeDecodeError:
                        pass

    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write(README)

    zpath = os.path.join(ROOT, "fedhetx_anonymous_supplement.zip")
    if os.path.exists(zpath):
        os.remove(zpath)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for r, _, files in os.walk(OUT):
            for fn in files:
                p = os.path.join(r, fn)
                z.write(p, arcname=os.path.join("fedhetx", os.path.relpath(p, OUT)))
    print("copied %d files, scrubbed %d" % (copied, scrubbed))
    print("bundle: %s (%.0f KB)" % (zpath, os.path.getsize(zpath) / 1024))


if __name__ == "__main__":
    main()
