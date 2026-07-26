"""Leak-check a directory or zip for double-blind identifying information.

Run this on the anonymised bundle before every submission upload.

    python fedhetx/check_anon.py                 # checks ./anon (or the repo)
    python fedhetx/check_anon.py path/to/bundle.zip
    python fedhetx/check_anon.py --self          # check the working tree

Design note: this script ships *inside* the anonymous bundle, so it must not
contain the authors' identity. Identity terms are discovered at runtime from
(a) the local git config, (b) the absolute path of the checkout, and (c) an
optional `.anonidentity` file (one term per line) which is git-ignored. Generic
patterns -- e-mail addresses, personal URLs, ORCIDs, funding and acknowledgement
sections, user home paths -- are always checked.

Exit status is 0 when clean, 1 when anything identifying is found.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

TEXT_EXT = {".py", ".md", ".txt", ".tex", ".bib", ".json", ".html", ".css",
            ".js", ".yml", ".yaml", ".cfg", ".toml", ".ini", ".sh", ".bat", ""}
SKIP_DIR = {".git", "__pycache__", ".mypy_cache", ".venv", "node_modules",
            ".ipynb_checkpoints", ".pytest_cache"}

# Generic patterns that are identifying regardless of who the authors are.
GENERIC = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "e-mail address"),
    (re.compile(r"github\.com/(?!\s)[\w.-]+", re.I), "GitHub URL"),
    (re.compile(r"gitlab\.com/[\w.-]+", re.I), "GitLab URL"),
    (re.compile(r"orcid\.org/[\d-]+", re.I), "ORCID"),
    (re.compile(r"linkedin\.com/in/[\w.-]+", re.I), "LinkedIn URL"),
    (re.compile(r"[Cc]:[\\/]Users[\\/][^\\/\s\"']+"), "Windows home path"),
    (re.compile(r"/home/[^/\s\"']+"), "POSIX home path"),
    (re.compile(r"/Users/[^/\s\"']+"), "macOS home path"),
    (re.compile(r"\\(?:section|paragraph)\*?\{\s*Acknowledge?ments?\s*\}", re.I),
     "acknowledgements section"),
    (re.compile(r"\b(?:grant|award)\s+(?:no\.?|number)\s*[\w-]+", re.I), "funding/grant id"),
]

# Allowed placeholders: these are deliberately anonymous.
ALLOW = re.compile(
    r"anonymous@example\.org|anonymous\.4open\.science|noreply@|"
    r"example\.com|your\.email@|user@host|mailto:anonymous",
    re.I)


def identity_terms():
    """Discover author-identifying strings at runtime (never hard-coded)."""
    terms = set()

    def add(s):
        s = (s or "").strip()
        if len(s) >= 3:
            terms.add(s.lower())
            # also the whitespace-free and separator variants of a full name
            terms.add(re.sub(r"\s+", "", s).lower())
            for part in re.split(r"[\s._-]+", s):
                if len(part) >= 4:
                    terms.add(part.lower())

    for key in ("user.name", "user.email"):
        try:
            out = subprocess.run(["git", "config", "--get", key], cwd=ROOT,
                                 capture_output=True, text=True, timeout=10)
            if out.returncode == 0:
                val = out.stdout.strip()
                add(val)
                if "@" in val:
                    add(val.split("@")[0])
        except Exception:
            pass

    # the checkout path often contains the account/display name
    for part in re.split(r"[\\/]+", ROOT):
        if part.lower() in ("c:", "users", "documents", "github", "", "home"):
            continue
        if part.lower() == os.path.basename(ROOT).lower():
            continue
        add(part)

    idfile = os.path.join(ROOT, ".anonidentity")
    if os.path.exists(idfile):
        for line in open(idfile, encoding="utf-8", errors="replace"):
            if line.strip() and not line.startswith("#"):
                add(line)

    # never flag these as identity
    return {t for t in terms if t not in {"fedhetx", "fedhtex", "paper", "code",
                                          "results", "figs", "main", "src"}}


def iter_files(target):
    """Yield (display_name, text) for every text file in a dir or zip."""
    if target.lower().endswith(".zip"):
        with zipfile.ZipFile(target) as z:
            for n in z.namelist():
                if n.endswith("/") or os.path.splitext(n)[1].lower() not in TEXT_EXT:
                    continue
                try:
                    yield n, z.read(n).decode("utf-8", "replace")
                except Exception:
                    continue
        return
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR]
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            if os.path.splitext(fn)[1].lower() not in TEXT_EXT:
                continue
            try:
                yield os.path.relpath(p, target), open(
                    p, encoding="utf-8", errors="replace").read()
            except Exception:
                continue


def scan(target, terms):
    hits = []
    for name, text in iter_files(target):
        # This file's own source *contains* the leak patterns by construction,
        # so scanning it would always self-report.
        if os.path.basename(name) == os.path.basename(__file__):
            continue
        for i, line in enumerate(text.split("\n"), 1):
            low = line.lower()
            for t in terms:
                if t in low:
                    hits.append((name, i, f"identity term {t!r}", line.strip()[:96]))
            for pat, what in GENERIC:
                for m in pat.finditer(line):
                    if ALLOW.search(m.group(0)):
                        continue
                    hits.append((name, i, what, m.group(0)[:96]))
    return hits


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    if args:
        target = os.path.abspath(args[0])
    elif os.path.isdir(os.path.join(ROOT, "anon")) and "--self" not in argv:
        target = os.path.join(ROOT, "anon")
    else:
        target = ROOT

    if not os.path.exists(target):
        print(f"no such target: {target}")
        return 1

    terms = identity_terms()
    print(f"scanning {target}")
    print(f"identity terms discovered: {len(terms)}"
          f"{' (none -- git config unavailable)' if not terms else ''}")
    hits = scan(target, terms)

    if not hits:
        print("\nCLEAN: no identifying information found.")
        return 0

    print(f"\n{len(hits)} POTENTIAL LEAK(S):\n")
    for name, line, what, snippet in hits[:200]:
        print(f"  {name}:{line}: {what}\n      {snippet}")
    if len(hits) > 200:
        print(f"  ... and {len(hits) - 200} more")
    print("\nFAILED: resolve every hit above before uploading.")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
