"""
Paper Figure 3: does each method's I2 track the high-budget reference I2
(a direct measurement, not ground truth)? Points are per-feature means over
all seeds in oracle_i2_adult.json; the printed rho is the mean per-seed Spearman.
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
feats = r.get("features_mean", r["features"])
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

fig, (axL, axR) = plt.subplots(1, 2, figsize=(3.45, 1.86), sharex=True, sharey=True)

def panel(ax, y, color, title, rho, ylab, labels):
    ax.plot([0, 1], [0, 1], ls=(0, (4, 3)), lw=0.8, color="0.6", zorder=1)
    ax.scatter(oracle, y, s=13, facecolor=color, edgecolor="white",
               linewidth=0.6, zorder=3, clip_on=False)  # points at y=1 stay whole
    # label every point; offsets per panel keep labels off the diagonal and the rho box
    for nm, xo, yv in zip(names, oracle, y):
        if nm in labels:
            dx, dy, ha = labels[nm]
            ax.annotate({"education-num": "educ.", "hours-per-week": "hours", "marital-status": "marital",
                         "capital-gain": "cap-gain", "capital-loss": "cap-loss"}.get(nm, nm), (xo, yv), textcoords="offset points", xytext=(dx, dy),
                        ha=ha, va="center", fontsize=5.2, color="0.2", zorder=4)
    ax.set_title(title + r" (mean $" + chr(92) + "rho=%.2f$)" % rho, fontsize=7, pad=3)
    ax.set_xlim(0, 1.06); ax.set_ylim(0, 1.12)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=6.5)
    ax.set_aspect("equal")
    ax.set_xlabel(r"reference $I^2_{\mathrm{ref},j}$", fontsize=7, labelpad=1)
    if ylab:
        ax.set_ylabel(ylab, fontsize=7, labelpad=1)

panel(axL, fed, ACCENT, r"\textsc{FedHetX} $\hat I^2_j$" if plt.rcParams.get("text.usetex")
      else "FedHetX  $\\hat I^2_j$", sp_fed, r"estimated $\hat I^2_j$",
      {"age": (-3, 4, "right"), "education-num": (-3, -4, "center"), "hours-per-week": (-4, 5, "right"),
       "capital-gain": (4, -1, "left"), "capital-loss": (-1, -6, "center"), "workclass": (-3, -6, "center"),
       "marital-status": (-2, 6, "center"), "sex": (-4, 0, "right")})
panel(axR, naive_n, BASE, "naive, norm.", sp_nai, "",
      {"age": (2, -6, "center"), "education-num": (-4, 4, "right"), "hours-per-week": (4, 1, "left"),
       "capital-gain": (4, 2, "left"), "capital-loss": (-4, 3, "right"), "workclass": (4, -1, "left"),
       "marital-status": (2, -7, "center"), "sex": (4, 0, "left")})
fig.tight_layout(pad=0.2, w_pad=0.6)
out = os.path.join(FIG, "fig_adult.pdf")
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
print("wrote", out, "| FedHetX rho=%.3f  naive rho=%.3f" % (sp_fed, sp_nai))
