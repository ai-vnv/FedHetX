"""
Enforce the "one paragraph = one continuous line" rule on a .tex file.

Joins hard-wrapped prose lines into single lines. Deliberately conservative:
never touches comments, preamble macros, math/verbatim/tabular/algorithmic
environments, or any line beginning with a control sequence.
Run:  python fix_wrap.py ../main.tex
"""
import re
import sys

path = sys.argv[1]
src = open(path, encoding="utf-8").read()
head, sep, body = src.partition(r"\begin{document}")

PROTECT = ("equation", "align", "tabular", "algorithmic", "algorithm",
           "tikzpicture", "verbatim", "minipage", "figure", "table",
           "proposition", "proof", "definition", "assumption", "corollary")

lines = body.split("\n")
out = []
depth = 0
for line in lines:
    s = line.strip()
    b = re.search(r"\\begin\{(\w+)", s)
    e = re.search(r"\\end\{(\w+)", s)
    if b and b.group(1) in PROTECT:
        depth += 1
    inside = depth > 0
    if e and e.group(1) in PROTECT:
        depth = max(0, depth - 1)

    joinable = (
        out and not inside
        and s and not s.startswith(("%", "\\", "}", "&", "$"))
        and out[-1].strip()
        and not out[-1].strip().startswith(("%", "}"))
        and not re.search(r"\\\\\s*$", out[-1])
    )
    if joinable:
        out[-1] = out[-1].rstrip() + " " + s
    else:
        out.append(line)

new = head + sep + "\n".join(out)
if new != src:
    open(path, "w", encoding="utf-8").write(new)
    print("rewrapped: %s" % path)
else:
    print("no change: %s" % path)
