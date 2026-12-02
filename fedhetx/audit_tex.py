"""LaTeX audit: labels, references, captions, escaping, and line wrapping.

Pure-local static checks over the manuscript sources. Run before every rebuild;
it is the cheap half of the pre-submission check that the LaTeX log cannot do
(the log will not tell you that a figure has no caption, that a label is never
referenced, or that a stray ``%`` silently ate a line).

Usage:
    python fedhetx/audit_tex.py                 # audits Paper/*.tex
    python fedhetx/audit_tex.py Paper/FedHetX.tex
    python fedhetx/audit_tex.py --strict        # exit 1 on warnings too

Exit status is 0 when no errors are found, 1 otherwise.
"""
from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PAPER = os.path.join(ROOT, "Paper")

# \label{...} / \ref-family / \cite-family / bib keys
RE_LABEL = re.compile(r"\\label\{([^}]*)\}")
RE_REF = re.compile(r"\\(?:ref|eqref|autoref|Cref|cref)\{([^}]*)\}")
RE_CITE = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}")
RE_BIBKEY = re.compile(r"^@\w+\{([^,]+),", re.M)
RE_ENVOPEN = re.compile(r"\\begin\{(figure\*?|table\*?|algorithm)\}")
RE_INCLUDE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}")


def strip_comments(text: str) -> str:
    """Remove LaTeX comments without touching escaped \\%."""
    out = []
    for line in text.split("\n"):
        i, esc = 0, False
        cut = len(line)
        while i < len(line):
            if line[i] == "\\":
                esc = not esc
            elif line[i] == "%" and not esc:
                cut = i
                break
            else:
                esc = False
            i += 1
        out.append(line[:cut])
    return "\n".join(out)


def env_blocks(text: str, name: str):
    """Yield the body of each \\begin{name}...\\end{name} block.

    `name` is a literal environment name (e.g. "figure", "figure*"). Float
    environments do not nest in practice, so a straight scan is sufficient.
    """
    begin, end = "\\begin{" + name + "}", "\\end{" + name + "}"
    i = 0
    while True:
        b = text.find(begin, i)
        if b == -1:
            return
        e = text.find(end, b + len(begin))
        if e == -1:
            return
        yield text[b + len(begin):e]
        i = e + len(end)


def audit(path: str):
    """Return (errors, warnings) for one .tex file."""
    errors, warnings = [], []
    raw = open(path, encoding="utf-8", errors="replace").read()
    text = strip_comments(raw)
    name = os.path.relpath(path, ROOT)

    labels = RE_LABEL.findall(text)
    refs = {r.strip() for group in RE_REF.findall(text) for r in group.split(",")}
    cites = {c.strip() for group in RE_CITE.findall(text) for c in group.split(",")}

    # duplicate labels
    for lab in sorted({l for l in labels if labels.count(l) > 1}):
        errors.append(f"{name}: duplicate \\label{{{lab}}}")

    # dangling \ref
    for r in sorted(refs - set(labels)):
        if r:
            errors.append(f"{name}: \\ref{{{r}}} has no matching \\label")

    # unreferenced labels (warning only: some labels exist for the supplement)
    for lab in sorted(set(labels) - refs):
        warnings.append(f"{name}: \\label{{{lab}}} is never referenced")

    # floats without captions or labels
    for env in ("figure", "figure*", "table", "table*", "algorithm"):
        for body in env_blocks(text, env):
            head = re.sub(r"\s+", " ", body.strip())[:48]
            if "\\caption" not in body:
                errors.append(f"{name}: {env} block without \\caption -- '{head}'")
            elif "\\label" not in body:
                warnings.append(f"{name}: {env} block without \\label -- '{head}'")

    # graphics files that do not exist
    for g in RE_INCLUDE.findall(text):
        cands = [os.path.join(PAPER, g), os.path.join(PAPER, "figs", g),
                 os.path.join(ROOT, "figs", g)]
        cands += [c + ext for c in list(cands) for ext in (".pdf", ".png")]
        if not any(os.path.exists(c) for c in cands):
            errors.append(f"{name}: \\includegraphics{{{g}}} -- file not found")

    # bare % that should be \%  (a real one silently truncates the line)
    for i, line in enumerate(raw.split("\n"), 1):
        if re.search(r"(?<!\\)%", line):
            before = line.split("%", 1)[0]
            if re.search(r"\d\s*$", before) and "\\%" not in line:
                warnings.append(f"{name}:{i}: '%' right after a number -- did you mean \\%?")

    # citations resolvable against references.bib
    bib = os.path.join(PAPER, "references.bib")
    if os.path.exists(bib) and cites:
        keys = set(RE_BIBKEY.findall(open(bib, encoding="utf-8", errors="replace").read()))
        for c in sorted(cites - keys):
            if c:
                errors.append(f"{name}: \\cite{{{c}}} not present in references.bib")
        for k in sorted(keys - cites):
            warnings.append(f"references.bib: '{k}' is never cited by {name}")

    return errors, warnings


def main(argv):
    strict = "--strict" in argv
    args = [a for a in argv if not a.startswith("--")]
    if args:
        targets = [os.path.abspath(a) for a in args]
    else:
        targets = sorted(os.path.join(PAPER, f) for f in os.listdir(PAPER)
                         if f.endswith(".tex") and not f.startswith("aaai"))

    all_err, all_warn = [], []
    for t in targets:
        if not os.path.exists(t):
            all_err.append(f"missing file: {t}")
            continue
        e, w = audit(t)
        all_err += e
        all_warn += w

    for w in all_warn:
        print(f"  warn : {w}")
    for e in all_err:
        print(f"  ERROR: {e}")
    print(f"\naudit_tex: {len(all_err)} error(s), {len(all_warn)} warning(s) "
          f"over {len(targets)} file(s)")
    return 1 if (all_err or (strict and all_warn)) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
