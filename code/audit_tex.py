"""
Mechanical LaTeX compliance audit for main.tex:
  - every figure/table has \caption and \label, and is \ref'd in the text
  - no bare unescaped % inside text
  - reports paragraph line-wrapping (the "one paragraph = one line" rule)
Run:  python audit_tex.py ../main.tex
"""
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "../main.tex"
t = open(path, encoding="utf-8").read()
body = t[t.find(r"\begin{document}"):]

figs = re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", body, re.S)
tabs = re.findall(r"\\begin\{table\}.*?\\end\{table\}", body, re.S)

problems = 0
for envs, name in [(figs, "figure"), (tabs, "table")]:
    for e in envs:
        lab = re.search(r"\\label\{([^}]+)\}", e)
        cap = re.search(r"\\caption\{", e)
        if not cap:
            print("  %-7s MISSING \\caption" % name); problems += 1; continue
        if not lab:
            print("  %-7s MISSING \\label" % name); problems += 1; continue
        if (r"\ref{" + lab.group(1) + "}") not in body:
            print("  %-7s %s : never \\ref'd in text" % (name, lab.group(1)))
            problems += 1

print("figures=%d  tables=%d  caption/label/ref problems=%d"
      % (len(figs), len(tabs), problems))

# bare unescaped % in non-comment lines
bare = []
for i, line in enumerate(body.split("\n"), 1):
    if line.lstrip().startswith("%"):
        continue
    for m in re.finditer(r"%", line):
        if m.start() == 0 or line[m.start() - 1] != "\\":
            bare.append(i)
            break
print("lines with a bare unescaped %%: %d %s"
      % (len(bare), ("-> " + str(bare[:8])) if bare else ""))

# paragraph wrapping: a text line that is short and followed by more prose
wrapped = 0
lines = body.split("\n")
for i, l in enumerate(lines[:-1]):
    s = l.strip()
    if not s or s.startswith("%") or s.startswith("\\") or s.startswith("}"):
        continue
    nxt = lines[i + 1].strip()
    if nxt and not nxt.startswith(("%", "\\", "}", "&")):
        wrapped += 1
print("prose lines followed by more prose (i.e. hard-wrapped paragraphs): %d" % wrapped)
print("  (0 == every paragraph is already one continuous line)")
