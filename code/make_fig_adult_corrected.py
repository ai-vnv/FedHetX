"""
Corrected flagship real-data figure: FedHetX I2 tracks the TRUE oracle I2, naive
dispersion does not. Replaces the old fig_adult.pdf (which showed the retracted
capital-gain-is-noise seed-0 story). Data: results/oracle_i2_adult.json.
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
    import fig_style  # noqa: applies the paper's mpl style if present
except Exception:
    pass

r = json.load(open(os.path.join(RES, "oracle_i2_adult.json")))
feats = r["features"]
ms = r.get("multiseed", {})
sp_fed = ms.get("FedHetX_I2_vs_oracle_I2", {}).get("mean")
sp_nai = ms.get("naive_vs_oracle_I2", {}).get("mean")

# sort features by TRUE oracle I2 (descending) so the eye follows the truth
feats = sorted(feats, key=lambda f: -f["oracle_I2"])
names = [f["feature"] for f in feats]
oracle = np.array([f["oracle_I2"] for f in feats])
fed = np.array([f["I2_hat"] for f in feats])
# normalise naive to [0,1] for plotting on the same axis
naive = np.array([f["naive"] for f in feats])
naive_n = naive / naive.max()
x = np.arange(len(names))

if sp_fed is None:
    sp_fed = stats.spearmanr(fed, oracle)[0]
    sp_nai = stats.spearmanr(naive, oracle)[0]

fig, ax = plt.subplots(figsize=(6.8, 2.8))
ax.bar(x, naive_n, width=0.6, color="0.86", edgecolor="0.6", linewidth=0.4,
       label="naive dispersion (norm.)", zorder=1)
ax.plot(x, oracle, "D", color="black", ms=6, label="true oracle $I^2$ (ground truth)", zorder=3)
ax.plot(x, fed, "o", color="#1f6fb4", ms=6, label="FedHetX $\\hat I^2$", zorder=3)
for xi, o, fv in zip(x, oracle, fed):
    ax.plot([xi, xi], [o, fv], color="#1f6fb4", lw=0.8, alpha=0.5, zorder=2)

ax.set_ylabel(r"$I^2_j$")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
ax.set_ylim(0, 1.05)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01),
          fontsize=6.5, handletextpad=0.4, columnspacing=1.0)
ax.text(0.985, 0.93,
        "Spearman vs truth:  FedHetX %.2f   naive %.2f" % (sp_fed, sp_nai),
        transform=ax.transAxes, ha="right", va="top", fontsize=7,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", lw=0.5))
fig.tight_layout()
out = os.path.join(FIG, "fig_adult.pdf")
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
print("wrote", out)
print("FedHetX tracks oracle at Spearman %.3f ; naive at %.3f" % (sp_fed, sp_nai))
