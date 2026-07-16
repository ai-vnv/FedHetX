"""Add \label{} to each supplementary figure and an in-text \ref{} for it."""
import re

P = "../supplementary.tex"
t = open(P, encoding="utf-8").read()

SPEC = [
    ("fig_ksweep.pdf",     "fig:supp-synth",
     r"Figure~\ref{fig:supp-synth} collects these three studies."),
    ("fig_noniid.pdf",     "fig:supp-noniid",
     r"Figure~\ref{fig:supp-noniid} shows the sweep."),
    ("fig_rb.pdf",         "fig:supp-rb",
     r"Figure~\ref{fig:supp-rb} plots the decay."),
    ("fig_mnist.pdf",      "fig:supp-mnist",
     r"Figure~\ref{fig:supp-mnist} shows the three per-superpixel maps."),
    ("fig_robustness.pdf", "fig:supp-robust",
     r"Figure~\ref{fig:supp-robust} shows both panels."),
]

blocks = re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", t, re.S)
added = 0
for key, lab, sentence in SPEC:
    for b in blocks:
        if key not in b or r"\label{" in b:
            continue
        nb = b.replace(r"\end{figure}", "\\label{%s}\n\\end{figure}" % lab)
        t = t.replace(b, sentence + "\n\n" + nb, 1)
        added += 1
        break

open(P, "w", encoding="utf-8").write(t)
print("labels+refs added: %d" % added)
