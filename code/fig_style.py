"""Shared figure style for the FedHetX paper.

Rules: baselines recede (grays); FedHetX carries the single blue accent;
oracle is an outlined reference; ground-truth annotations are green; no
editorial titles inside figures (the caption carries the message); legends
never overlap data. Colours are colourblind-safe (ColorBrewer RdBu/PRGn).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RC = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.grid": True, "grid.alpha": 0.15, "grid.linewidth": 0.5,
    "grid.color": "0.55", "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 7,
    "figure.dpi": 200, "savefig.dpi": 200, "axes.titlesize": 8,
    "lines.linewidth": 1.4, "lines.markersize": 4.5,
}
plt.rcParams.update(RC)

# semantic palette
ACCENT = "#2166ac"       # FedHetX / the method
ACCENT_LT = "#92c5de"    # FedHetX secondary variant
BASE = "0.45"            # primary baseline (naive)
BASE_LT = "0.70"         # secondary baseline
TRUTH = "#1a9850"        # ground truth / injected signal
NULL = "0.55"            # correctly-null outcomes (open markers)
ORACLE_FACE = "white"    # oracle reference: outlined, not coloured
ORACLE_EDGE = "black"
