"""
Leak check for the anonymised submission bundle.

Fails loudly if the zip contains any document that discusses AI involvement or
the advisor, or any string that identifies the author. Run this before shipping
the supplement.
"""
from __future__ import annotations
import os
import re
import sys
import zipfile

ZIP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "fedhetx_anonymous_supplement.zip")

SENSITIVE_DOCS = ("PROVENANCE", "HANDOFF", "REWRITE_WORKSHEET",
                  "IMPLEMENTATION_PLAN", "AI_SESSION_MEMORY", "CITATION")

IDENTIFYING = re.compile(
    rb"adeliusa486|adel\.iu\.sa486|Users.adeel|OneDrive|"
    rb"AI-written|AI-generated|humanis|Claude|advisor|professor",
    re.I)

TEXT_EXT = (".py", ".md", ".tex", ".bib", ".txt", ".cff", ".yml", ".yaml")


def main() -> int:
    if not os.path.exists(ZIP):
        print("bundle not found: %s" % ZIP)
        return 1
    z = zipfile.ZipFile(ZIP)
    names = z.namelist()
    problems = 0

    docs = [n for n in names if any(k in n.upper() for k in SENSITIVE_DOCS)]
    print("sensitive documents inside : %s" % (docs if docs else "none"))
    problems += len(docs)

    hits = []
    for n in names:
        if n.endswith(TEXT_EXT):
            m = IDENTIFYING.search(z.read(n))
            if m:
                hits.append("%s (%r)" % (n, m.group(0).decode("utf-8", "replace")))
    print("identifying strings        : %s" % (hits if hits else "none"))
    problems += len(hits)

    print("files in bundle            : %d" % len(names))
    print("size                       : %.0f KB" % (os.path.getsize(ZIP) / 1024))
    print()
    if problems:
        print("RESULT: %d PROBLEM(S) -- do NOT submit this bundle" % problems)
        return 1
    print("RESULT: clean -- safe to submit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
