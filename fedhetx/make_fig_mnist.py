"""
Regenerates figs/fig_mnist.pdf from results/mnist_fedavg_ig.json.

(Previously this figure existed only as a committed binary with no generating
script -- a reproducibility gap. This closes it.)

Three 7x7 region panels: (a) mean |IG| attribution magnitude, (b) I-squared,
(c) BH-flagged regions. One shared perceptual colormap for the continuous
panels; the binary panel needs no colorbar. The injected region is outlined
in green (ground truth) in every panel.
"""
import os, json
import numpy as np
import fig_style as FS
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figs")

r = json.load(open(os.path.join(RES, "mnist_fedavg_ig.json")))
feats = sorted(r["features"], key=lambda f: f["region"])
G = int(np.sqrt(len(feats)))
mag = np.array([f["magnitude"] for f in feats]).reshape(G, G)
I2 = np.array([f["I2"] for f in feats]).reshape(G, G)
flag = np.array([f.get("flag_cal", f["flag"])
                 for f in feats]).reshape(G, G).astype(float)
inj = int(r["config"]["shift_region"])
iy, ix = divmod(inj, G)


def mark_injected(ax):
    ax.add_patch(Rectangle((ix - 0.5, iy - 0.5), 1, 1, fill=False,
                           edgecolor=FS.TRUTH, lw=1.8, zorder=5))


fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2))
panels = [
    (mag / max(mag.max(), 1e-12), "(a) attribution magnitude", "viridis", True),
    (I2, r"(b) $\hat I^2$ (scale-free)", "viridis", True),
    (flag, "(c) flagged (calibrated BH)", "Greys", False),
]
for ax, (Z, title, cmap, cbar) in zip(axes, panels):
    im = ax.imshow(Z, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    mark_injected(ax)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6)
    if cbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=6, width=0.5)
        cb.outline.set_linewidth(0.5)

h = [plt.Line2D([0], [0], marker="s", ls="none", color=FS.TRUTH,
                markerfacecolor="none", markeredgewidth=1.6,
                label="injected region (ground truth)", ms=7),
     plt.Line2D([0], [0], marker="s", ls="none", color="0.15",
                markerfacecolor="0.15", markeredgecolor="0.15",
                label="panel (c): flagged (black)", ms=7),
     plt.Line2D([0], [0], marker="s", ls="none", color="0.5",
                markerfacecolor="white", markeredgecolor="0.5",
                label="panel (c): not flagged (white)", ms=7)]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.10),
           fontsize=6.5, ncol=3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_mnist.pdf"), bbox_inches="tight")
plt.close(fig)
print("wrote figs/fig_mnist.pdf")
