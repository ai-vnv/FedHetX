"""Figures for the deep experiment battery (E4-E7) and real-data robustness."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figs")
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
    "lines.linewidth": 1.4, "lines.markersize": 4.5})
C = {"naive": "#b2182b", "fed": "#2166ac", "oracle": "#762a83", "reml": "#1a9850"}


def fig_nonident():
    r = json.load(open(os.path.join(RES, "e4_nonident.json")))
    v0 = np.array(r["v0"]); t2 = np.array(r["tau2_implied"])
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    ax.plot(v0, t2, "-", color="0.4", lw=1.5, label="identified set (one point expl.)")
    ax.axvline(r["vhat_mean"], color=C["fed"], lw=1.3, ls="--",
               label="replication $\\hat v$")
    ax.plot([r["vbar_true"]], [r["tau2_true"]], "*", color=C["reml"], ms=11,
            label="truth", zorder=5)
    ax.set_xlabel(r"assumed within-client var. $v_0$")
    ax.set_ylabel(r"implied $\hat\tau^2$")
    ax.set_title("Prop.~1: signal/noise split\nunidentified without replication", fontsize=7.5)
    ax.legend(fontsize=6.3, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_nonident.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_ksweep():
    r = json.load(open(os.path.join(RES, "e5_ksweep.json")))
    Ks = r["Ks"]; s = r["summary"]
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for name, lab, c, mk in [("naive", "naive", C["naive"], "s"),
                             ("fedhetx", "FedHetX", C["fed"], "o"),
                             ("oracle", "oracle", C["oracle"], "^")]:
        au = [s[name][str(k)]["auroc"] for k in Ks]
        ax.plot(Ks, au, marker=mk, color=c, lw=1.3, ms=4.5, label=lab)
    ax.axhline(0.5, ls=":", lw=0.6, color="black")
    ax.set_xscale("log"); ax.set_xticks(Ks); ax.set_xticklabels(Ks)
    ax.set_xlabel("number of clients $K$"); ax.set_ylabel("detection AUROC")
    ax.set_title("Consistency in $K$", fontsize=8); ax.legend(fontsize=6.8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ksweep.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_calibration():
    r = json.load(open(os.path.join(RES, "e7_calibration.json")))
    rows = r["rows"]
    tt = np.array([x["tau2_true"] for x in rows])
    fed = np.array([x["fedhetx"] for x in rows]); fsd = np.array([x["fedhetx_sd"] for x in rows])
    nai = np.array([x["naive"] for x in rows])
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    lim = [0, max(tt.max(), nai.max()) * 1.05]
    ax.plot(lim, lim, ":", color="black", lw=0.8, label="ideal $y=x$")
    ax.errorbar(tt, fed, yerr=fsd, fmt="o-", color=C["fed"], lw=1.2, ms=4,
                capsize=2, label="FedHetX")
    ax.plot(tt, nai, "s-", color=C["naive"], lw=1.2, ms=4, label="naive")
    ax.set_xlabel(r"true $\tau^2$"); ax.set_ylabel(r"estimated $\hat\tau^2$")
    ax.set_title("Calibration of $\\hat\\tau^2$", fontsize=8); ax.legend(fontsize=6.8, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_calibration.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_components():
    r = json.load(open(os.path.join(RES, "e6_components.json")))
    rows = r["rows"]
    rho = np.array([x["rho"] for x in rows])
    te = np.array([x["true_expl"] for x in rows]); ee = np.array([x["est_expl"] for x in rows])
    ts = np.array([x["true_samp"] for x in rows]); es = np.array([x["est_samp"] for x in rows])
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    ax.plot(rho, te, "-", color=C["reml"], lw=1.2, label="explainer (true)")
    ax.plot(rho, ee, "o", color=C["reml"], ms=4, label="explainer (est.)")
    ax.plot(rho, ts, "-", color=C["naive"], lw=1.2, label="sample (true)")
    ax.plot(rho, es, "s", color=C["naive"], ms=4, label="sample (est.)")
    ax.set_xlabel(r"explainer-noise share $\rho$")
    ax.set_ylabel("variance component")
    ax.set_title("Component recovery (Prop.~2)", fontsize=8); ax.legend(fontsize=6.3, loc="center left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_components.pdf"), bbox_inches="tight"); plt.close(fig)


def _panel(ax, r, title):
    feats = r["features"]; names = [f["feature"] for f in feats]
    I2 = np.array([f["I2"] for f in feats]); lo = np.array([f["I2lo"] for f in feats])
    hi = np.array([f["I2hi"] for f in feats]); naive = np.array([f["naive_norm"] for f in feats])
    inj = np.array([f["injected"] for f in feats]); flag = np.array([f["flag"] for f in feats])
    x = np.arange(len(names))
    ax.bar(x, naive, width=0.6, color="0.82", edgecolor="0.6", linewidth=0.4, zorder=1)
    yerr = np.vstack([I2 - lo, hi - I2])
    for i in range(len(x)):
        c = C["reml"] if inj[i] else (C["fed"] if flag[i] else C["naive"])
        ax.errorbar(x[i], I2[i], yerr=yerr[:, i:i+1], fmt="o", ms=4.5, color=c,
                    ecolor=c, elinewidth=1.0, capsize=2, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=6)
    ax.set_ylim(0, 1.02); ax.set_title(title, fontsize=7.5); ax.set_ylabel(r"$\hat I^2_j$")


def fig_robustness():
    cg = json.load(open(os.path.join(RES, "real_credit-g_kernelshap.json")))
    ap = json.load(open(os.path.join(RES, "real_adult_permutation.json")))
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.9))
    _panel(ax[0], cg, "(a) credit-g, $K{=}6$, KernelSHAP")
    _panel(ax[1], ap, "(b) Adult, $K{=}8$, permutation")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_robustness.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_noniid():
    o = json.load(open(os.path.join(RES, "noniid.json")))
    labels = list(o.keys()); x = np.arange(len(labels))
    fed = [o[k]["fed_auroc"] for k in labels]; nai = [o[k]["naive_auroc"] for k in labels]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot(x, fed, "o-", color=C["fed"], label="FedHetX")
    ax.plot(x, nai, "s-", color=C["naive"], label="naive")
    ax.axhline(0.5, ls=":", lw=0.7, color="0.3")
    ax.set_xticks(x); ax.set_xticklabels(["balanced", "mild", "strong", "extreme"], fontsize=7)
    ax.set_xlabel("client-size imbalance (non-IID severity)")
    ax.set_ylabel("detection AUROC"); ax.set_ylim(0.5, 0.95)
    ax.set_title("FedHetX advantage grows with non-IID", fontsize=8)
    ax.legend(loc="center right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_noniid.pdf"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    fig_nonident(); fig_ksweep(); fig_calibration(); fig_components(); fig_robustness(); fig_noniid()
    print("deep figures written:",
          [f for f in sorted(os.listdir(FIG)) if f.split("_")[0] in ("fig",)])
