"""
Publication-quality figures for the FedHetX paper, built ONLY from results/*.json
(the real Monte-Carlo output). No numbers are hand-entered here.
Outputs vector PDFs into ../figs/.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figs")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.grid": True, "grid.alpha": 0.16, "grid.linewidth": 0.5, "grid.color": "0.55",
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7,
    "figure.dpi": 200, "savefig.dpi": 200, "axes.titlesize": 8.5,
    "lines.linewidth": 1.4, "lines.markersize": 4.5,
})
# ColorBrewer-based professional, colourblind-safe palette
C = {"naive": "#b2182b", "size": "#ef8a62", "dl": "#2166ac", "fed": "#2166ac",
     "reml": "#1a9850", "oracle": "#762a83", "kh": "#2166ac", "wald": "#b2182b"}

q1 = json.load(open(os.path.join(RES, "q1.json")))
q2 = json.load(open(os.path.join(RES, "q2.json")))
q3 = json.load(open(os.path.join(RES, "q3.json")))


# ---------- Figure 1: Q1 recovery (RMSE + AUROC by method) ----------
def fig_recovery():
    order = ["Naive dispersion", "Size regression", "FedHetX-DL",
             "FedHetX-REML", "Oracle v_k"]
    short = ["Naive", "Size reg.", "FedHetX\n-DL", "FedHetX\n-REML", "Oracle"]
    cols = [C["naive"], C["size"], C["dl"], C["reml"], C["oracle"]]
    rmse = [q1["rows"][m]["rmse"] for m in order]
    auroc = [q1["rows"][m]["auroc"] for m in order]
    auroc_sd = [q1["rows"][m]["auroc_sd"] for m in order]

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    x = np.arange(len(order))
    ax[0].bar(x, rmse, color=cols, width=0.7, edgecolor="black", linewidth=0.4)
    ax[0].set_ylabel(r"RMSE of $\hat\tau^2_j$")
    ax[0].set_xticks(x); ax[0].set_xticklabels(short, fontsize=7)
    ax[0].set_title("(a) Estimation error (lower better)", fontsize=8)

    ax[1].bar(x, auroc, yerr=auroc_sd, color=cols, width=0.7,
              edgecolor="black", linewidth=0.4, capsize=2,
              error_kw=dict(lw=0.6))
    ax[1].axhline(0.5, ls="--", lw=0.6, color="black")
    ax[1].set_ylabel("AUROC (detect heterogeneous features)")
    ax[1].set_ylim(0.45, 1.0)
    ax[1].set_xticks(x); ax[1].set_xticklabels(short, fontsize=7)
    ax[1].set_title("(b) Detection (higher better)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_recovery.pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------- Figure 2: Q2 small-K (truncation + coverage) ----------
def fig_smallK():
    Ks = q2["config"]["Ks"]
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    # (a) zero-truncation rate
    for e, c, mk in [("DL", C["naive"], "o"), ("REML", C["reml"], "s")]:
        vals = [q2["trunc"][e][str(k)] for k in Ks]
        ax[0].plot(Ks, vals, marker=mk, color=c, label=e, lw=1.2, ms=4)
    ax[0].set_xlabel("number of clients $K$")
    ax[0].set_ylabel(r"$P(\hat\tau^2_j = 0)$  (\%)")
    ax[0].set_xticks(Ks)
    ax[0].set_title("(a) Zero-truncation of heterogeneity", fontsize=8)
    ax[0].legend(fontsize=7)

    # (b) mu CI coverage KH vs Wald
    kh = [q2["mu_cover_kh"][str(k)] for k in Ks]
    wa = [q2["mu_cover_wald"][str(k)] for k in Ks]
    ax[1].plot(Ks, kh, marker="o", color=C["kh"], label="Knapp--Hartung", lw=1.2, ms=4)
    ax[1].plot(Ks, wa, marker="s", color=C["wald"], label="Wald", lw=1.2, ms=4)
    ax[1].axhline(95, ls="--", lw=0.6, color="black")
    ax[1].set_xlabel("number of clients $K$")
    ax[1].set_ylabel(r"95\% CI coverage of $\mu_j$ (\%)")
    ax[1].set_xticks(Ks); ax[1].set_ylim(83, 100)
    ax[1].set_title("(b) Interval calibration", fontsize=8)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_smallk.pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------- Figure 3: Q3 per-feature I2 vs naive (forest) ----------
def fig_i2():
    feats = q3["features"]
    j = np.array([f["j"] for f in feats])
    I2 = np.array([f["I2"] for f in feats])
    lo = np.array([f["I2lo"] for f in feats])
    hi = np.array([f["I2hi"] for f in feats])
    naive = np.array([f["naive_norm"] for f in feats])
    planted = np.array([f["planted"] for f in feats])
    decoy = np.array([f["decoy"] for f in feats])

    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    # naive score as light bars
    ax.bar(j, naive, width=0.6, color="0.8", edgecolor="0.6", linewidth=0.4,
           label="naive dispersion (normalised)", zorder=1)
    # I2 with Q-profile CI
    yerr = np.vstack([I2 - lo, hi - I2])
    col = np.where(planted, C["reml"], np.where(decoy, C["naive"], C["dl"]))
    for i in range(len(j)):
        ax.errorbar(j[i], I2[i], yerr=yerr[:, i:i+1], fmt="o", ms=4.5,
                    color=col[i], ecolor=col[i], elinewidth=1.0, capsize=2,
                    zorder=3)
    # legend proxies
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C["reml"],
               label="shifted feature (true signal)", ms=6),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C["naive"],
               label="noisy decoy (homogeneous)", ms=6),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C["dl"],
               label="other feature", ms=6),
    ]
    ax.legend(handles=handles, fontsize=7, loc="upper right")
    ax.set_xlabel("feature index $j$")
    ax.set_ylabel(r"$\hat I^2_j$ (Q-profile CI)")
    ax.set_xticks(j); ax.set_ylim(0, 1.0)
    ax.set_title("Naive dispersion flags noisy decoys; "
                 r"$\hat I^2_j$ separates true signal", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_i2.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_rb():
    path = os.path.join(RES, "rb.json")
    if not os.path.exists(path):
        print("skip fig_rb"); return
    r = json.load(open(path))
    rows = r["rows"]
    minrb = np.array([x["min_rb"] for x in rows])
    absbias = np.array([x["abs_bias"] for x in rows])
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    ax.loglog(minrb, absbias, "o-", color=C["reml"], lw=1.3, ms=5,
              label=r"$|\mathrm{bias}(\hat\tau^2)|$")
    # 1/min(R,B) reference slope anchored at first point
    ref = absbias[0] * minrb[0] / minrb
    ax.loglog(minrb, ref, "--", color="0.5", lw=0.9, label=r"$\propto 1/\min(R,B)$")
    ax.set_xlabel(r"$\min(R,B)$")
    ax.set_ylabel(r"$|\mathrm{bias}(\hat\tau^2_j)|$")
    ax.set_title("Finite-$(R,B)$ bias (Cor.~1)", fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_rb.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_adult():
    path = os.path.join(RES, "adult_real.json")
    if not os.path.exists(path):
        print("skip fig_adult (no results)"); return
    r = json.load(open(path))
    feats = r["features"]
    names = [f["feature"] for f in feats]
    I2 = np.array([f["I2"] for f in feats])
    lo = np.array([f["I2lo"] for f in feats])
    hi = np.array([f["I2hi"] for f in feats])
    naive = np.array([f["naive_norm"] for f in feats])
    inj = np.array([f["injected"] for f in feats])
    flag = np.array([f["flag_fedhetx"] for f in feats])
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.bar(x, naive, width=0.6, color="0.82", edgecolor="0.6", linewidth=0.4,
           label="naive dispersion (normalised)", zorder=1)
    yerr = np.vstack([I2 - lo, hi - I2])
    for i in range(len(x)):
        c = C["reml"] if inj[i] else (C["dl"] if flag[i] else C["naive"])
        ax.errorbar(x[i], I2[i], yerr=yerr[:, i:i+1], fmt="o", ms=5,
                    color=c, ecolor=c, elinewidth=1.1, capsize=2.5, zorder=3)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C["reml"],
               label="injected-shift feature (known signal)", ms=6),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C["dl"],
               label=r"flagged heterogeneous ($p_{\mathrm{adj}}\leq 0.05$)", ms=6),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C["naive"],
               label="not flagged", ms=6),
    ]
    ax.legend(handles=handles, fontsize=6.5, loc="center right")
    ax.set_ylabel(r"$\hat I^2_j$ (Q-profile CI)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
    ax.set_ylim(0, 1.02)
    ax.set_title("Adult, split by occupation ($K{=}10$): "
                 "capital-gain has high naive dispersion but is noise, not signal",
                 fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_adult.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_recovery(); fig_smallK(); fig_i2(); fig_adult(); fig_rb()
    print("Figures written to", os.path.abspath(FIG))
    for f in sorted(os.listdir(FIG)):
        print("  ", f)
