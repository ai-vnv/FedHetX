"""Shared figure style for the FedHetX paper — refined, publication-grade.

Design goals (matching top ML/stats venues): serif type unified with the paper
body (Times/STIX), a restrained muted palette, minimal chartjunk (no top/right
spines, a whisper-light y-grid only), consistent line/marker weights, and vector
output. Semantic roles: baselines recede (gray), FedHetX carries the single blue
accent, ground truth is green/outlined, legends never overlap data.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RC = {
    # typography — unified with the paper's serif body
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    # axes / spines — thin, only left+bottom
    "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "0.2", "axes.labelcolor": "0.1",
    "text.color": "0.1", "xtick.color": "0.2", "ytick.color": "0.2",
    # ticks — short, outward, subtle
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    # grid — whisper-light, behind data, horizontal emphasis
    "axes.grid": True, "axes.grid.axis": "y",
    "grid.alpha": 0.9, "grid.linewidth": 0.5, "grid.color": "0.90",
    "axes.axisbelow": True,
    # legend — frameless, tight
    "legend.frameon": False, "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.2, "legend.borderaxespad": 0.3,
    # lines / markers — consistent, crisp
    "lines.linewidth": 1.6, "lines.markersize": 5,
    "lines.markeredgewidth": 0.6, "lines.solid_capstyle": "round",
    # output — crisp vector, tight
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
}
plt.rcParams.update(RC)

# refined, colourblind-safe semantic palette (Okabe-Ito derived)
ACCENT    = "#2166ac"   # FedHetX / the method  (deep blue)
ACCENT_LT = "#8fb8dd"   # FedHetX secondary
BASE      = "#8a8f98"   # primary baseline (naive) — cool gray
BASE_LT   = "#c3c7cd"   # secondary baseline
TRUTH     = "#1a9e5c"   # ground truth / injected signal (green)
WARN      = "#d1701a"   # attention / failure mode (muted orange)
NULL      = "#9aa0a8"   # correctly-null outcomes (open markers)
ORACLE_FACE = "white"   # oracle reference: outlined, not filled
ORACLE_EDGE = "0.15"
GRID = "0.90"


def finish(ax, xlabel=None, ylabel=None):
    """Small helper to apply consistent finishing touches to an axis."""
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.tick_params(length=3, width=0.8)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("0.2")
    return ax
