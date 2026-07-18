"""
Flagship real-data figure (professional 2-panel version):
does each method's I2 track the TRUE oracle I2? FedHetX hugs the diagonal
(Spearman 0.77); naive dispersion does not (0.28). Data: oracle_i2_adult.json.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figs")
try:
    import fig_style as S
    ACCENT, BASE, TRUTH = S.ACCENT, S.BASE, S.TRUTH
except Exception:
    ACCENT, BASE, TRUTH = "#2166ac", "0.45", "#1a9850"

r = json.load(open(os.path.join(RES, "oracle_i2_adult.json")))
feats = r["features"]
ms = r.get("multiseed", {})
sp_fed = ms.get("FedHetX_I2_vs_oracle_I2", {}).get("mean")
sp_nai = ms.get("naive_vs_oracle_I2", {}).get("mean")

names = [f["feature"] for f in feats]
oracle = np.array([f["oracle_I2"] for f in feats])
fed = np.array([f["I2_hat"] for f in feats])
naive = np.array([f["naive"] for f in feats])
naive_n = naive / naive.max()
if sp_fed is None:
    sp_fed = stats.spearmanr(fed, oracle)[0]
    sp_nai = stats.spearmanr(naive_n, oracle)[0]

fig, (axL, axR) = plt.subplots(1, 2, figsize=(6.6, 3.05), sharex=True, sharey=True)

def panel(ax, y, color, title, rho, ylab):
    ax.plot([0, 1], [0, 1], ls=(0, (4, 3)), lw=0.8, color="0.6", zorder=1)
    ax.scatter(oracle, y, s=34, facecolor=color, edgecolor="white",
               linewidth=0.6, zorder=3)
    # label a few salient points
    for nm, xo, yv in zip(names, oracle, y):
        if nm in ("capital-gain", "sex", "education-num"):
            ax.annotate(nm, (xo, yv), textcoords="offset points",
                        xytext=(4, -8 if nm != "sex" else 5), fontsize=6,
                        color="0.35")
    ax.set_title(title, fontsize=8.5, pad=4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel(r"true oracle $I^2_j$")
    if ylab:
        ax.set_ylabel(ylab)
    ax.text(0.05, 0.93, r"Spearman $\rho=%.2f$" % rho, transform=ax.transAxes,
            fontsize=8, va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", lw=0.5))

panel(axL, fed, ACCENT, r"\textsc{FedHetX} $\hat I^2_j$" if plt.rcParams.get("text.usetex")
      else "FedHetX  $\\hat I^2_j$", sp_fed, r"estimated $\hat I^2_j$")
panel(axR, naive_n, BASE, "naive dispersion (norm.)", sp_nai, "")
fig.tight_layout(w_pad=1.2)
out = os.path.join(FIG, "fig_adult.pdf")
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
print("wrote", out, "| FedHetX rho=%.3f  naive rho=%.3f" % (sp_fed, sp_nai))
