"""Build the anonymised double-blind supplement (code + results + figures).

Produces `anon/` and `fedhetx_anonymous_supplement.zip` at the repository root,
then leak-checks the result with `check_anon.py`. The manuscript sources under
`Paper/` are deliberately excluded: the supplement ships code and data only.

    python fedhetx/make_anon_bundle.py
    python fedhetx/make_anon_bundle.py --keep     # leave anon/ in place

The build fails loudly (non-zero exit, zip removed) if the leak check finds
anything identifying, so a contaminated bundle can never be produced silently.
"""
from __future__ import annotations

import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUTDIR = os.path.join(ROOT, "anon")
OUTZIP = os.path.join(ROOT, "fedhetx_anonymous_supplement.zip")

INCLUDE = ["fedhetx", "results", "figs", "dashboard"]
INCLUDE_FILES = ["README.md", "LICENSE", "conftest.py", "Makefile"]
SKIP_DIR = {"__pycache__", ".mypy_cache", ".pytest_cache", ".ipynb_checkpoints",
            ".git", ".venv"}
SKIP_EXT = {".pyc", ".pyo", ".log", ".aux", ".blg", ".bbl", ".synctex.gz"}
SKIP_FILE = {".anonidentity", ".DS_Store", "Thumbs.db"}


def keep(path):
    base = os.path.basename(path)
    return (base not in SKIP_FILE
            and os.path.splitext(base)[1].lower() not in SKIP_EXT)


def copy_tree(src, dst):
    n = 0
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR]
        rel = os.path.relpath(dirpath, src)
        target = os.path.join(dst, rel) if rel != "." else dst
        os.makedirs(target, exist_ok=True)
        for fn in filenames:
            s = os.path.join(dirpath, fn)
            if keep(s):
                shutil.copy2(s, os.path.join(target, fn))
                n += 1
    return n


def main(argv):
    if os.path.isdir(OUTDIR):
        shutil.rmtree(OUTDIR)
    os.makedirs(OUTDIR)

    total = 0
    for d in INCLUDE:
        src = os.path.join(ROOT, d)
        if os.path.isdir(src):
            c = copy_tree(src, os.path.join(OUTDIR, d))
            print(f"  + {d}/ ({c} files)")
            total += c
        else:
            print(f"  ! skipped missing directory: {d}/")
    for f in INCLUDE_FILES:
        src = os.path.join(ROOT, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUTDIR, f))
            print(f"  + {f}")
            total += 1
        else:
            print(f"  ! skipped missing file: {f}")

    # ---- leak check before anything is packaged -------------------------
    sys.path.insert(0, HERE)
    import check_anon  # noqa: E402

    print("\nleak-checking the bundle ...")
    terms = check_anon.identity_terms()
    hits = check_anon.scan(OUTDIR, terms)
    if hits:
        print(f"\n{len(hits)} POTENTIAL LEAK(S) -- bundle NOT packaged:\n")
        for name, line, what, snippet in hits[:60]:
            print(f"  {name}:{line}: {what}\n      {snippet}")
        if os.path.exists(OUTZIP):
            os.remove(OUTZIP)
        return 1
    print("  clean.")

    with zipfile.ZipFile(OUTZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, dirnames, filenames in os.walk(OUTDIR):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIR]
            for fn in filenames:
                p = os.path.join(dirpath, fn)
                z.write(p, os.path.relpath(p, OUTDIR))

    size = os.path.getsize(OUTZIP) / 1e6
    print(f"\nwrote {os.path.relpath(OUTZIP, ROOT)} ({total} files, {size:.1f} MB)")
    if "--keep" not in argv:
        shutil.rmtree(OUTDIR)
        print("removed anon/ (pass --keep to retain it)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
