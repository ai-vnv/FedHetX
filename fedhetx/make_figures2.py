"""Figures for the deep experiment battery (E4-E7) and real-data robustness.
Style rules live in fig_style.py."""
import os, json
import numpy as np
import fig_style as FS
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figs")


def fig_nonident():
    r = json.load(open(os.path.join(RES, "e4_nonident.json")))
    v0 = np.array(r["v0"]); t2 = np.array(r["tau2_implied"])
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.plot(v0, t2, "-", color="0.4", lw=1.5,
            label="identified set (one expl./client)")
    ax.axvline(r["vhat_mean"], color=FS.ACCENT, lw=1.3, ls="--",
               label="replication $\\hat v$")
    ax.plot([r["vbar_true"]], [r["tau2_true"]], "D", color=FS.TRUTH, ms=6,
            label="truth", zorder=5)
    ax.set_xlabel(r"assumed within-client var. $v_0$")
    ax.set_ylabel(r"implied $\hat\tau^2$")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_nonident.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_ksweep():
    r = json.load(open(os.path.join(RES, "e5_ksweep.json")))
    Ks = r["Ks"]; s = r["summary"]
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    for name, lab, c, mk, ls, mfc in [
            ("naive", "naive", FS.BASE, "s", "--", FS.BASE),
            ("fedhetx", "FedHetX", FS.ACCENT, "o", "-", FS.ACCENT),
            ("oracle", "oracle", "black", "^", ":", "white")]:
        au = np.array([s[name][str(k)]["auroc"] for k in Ks])
        se = np.array([s[name][str(k)].get("auroc_se", 0.0) for k in Ks])
        ax.errorbar(Ks, au, yerr=se, marker=mk, color=c, ls=ls, lw=1.2, ms=4,
                    label=lab, markerfacecolor=mfc, markeredgecolor=c,
                    capsize=2, elinewidth=0.7)
    ax.axhline(0.5, ls=":", lw=0.6, color="black")
    ax.set_xscale("log"); ax.set_xticks(Ks); ax.set_xticklabels(Ks)
    ax.set_xlabel("number of clients $K$"); ax.set_ylabel("detection AUROC")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_ksweep.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_calibration():
    r = json.load(open(os.path.join(RES, "e7_calibration.json")))
    rows = r["rows"]
    tt = np.array([x["tau2_true"] for x in rows])
    fed = np.array([x["fedhetx"] for x in rows])
    fsd = np.array([x.get("fedhetx_se", x["fedhetx_sd"]) for x in rows])
    nai = np.array([x["naive"] for x in rows])
    nse = np.array([x.get("naive_se", 0.0) for x in rows])
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    lim = [0, max(tt.max(), nai.max()) * 1.05]
    ax.plot(lim, lim, ":", color="black", lw=0.8, label="ideal $y=x$")
    ax.errorbar(tt, fed, yerr=fsd, fmt="o-", color=FS.ACCENT, lw=1.2, ms=4,
                capsize=2, label="FedHetX")
    ax.errorbar(tt, nai, yerr=nse, fmt="s--", color=FS.BASE, lw=1.2, ms=4,
                capsize=2, elinewidth=0.7, label="naive")
    ax.set_xlabel(r"true $\tau^2$"); ax.set_ylabel(r"estimated $\hat\tau^2$")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_calibration.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_components():
    r = json.load(open(os.path.join(RES, "e6_components.json")))
    rows = r["rows"]
    rho = np.array([x["rho"] for x in rows])
    te = np.array([x["true_expl"] for x in rows])
    ee = np.array([x["est_expl"] for x in rows])
    ts = np.array([x["true_samp"] for x in rows])
    es = np.array([x["est_samp"] for x in rows])
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.plot(rho, te, "-", color=FS.ACCENT, lw=1.2, label="explainer (true)")
    ee_se = np.array([x.get("est_expl_se", 0.0) for x in rows])
    ax.errorbar(rho, ee, yerr=ee_se, fmt="o", color=FS.ACCENT, ms=4,
                markerfacecolor="white", capsize=2, elinewidth=0.7,
                label="explainer (est.)")
    ax.plot(rho, ts, "-", color=FS.BASE, lw=1.2, label="sample (true)")
    es_se = np.array([x.get("est_samp_se", 0.0) for x in rows])
    ax.errorbar(rho, es, yerr=es_se, fmt="s", color=FS.BASE, ms=4,
                markerfacecolor="white", capsize=2, elinewidth=0.7,
                label="sample (est.)")
    ax.set_xlabel(r"explainer-noise share $s$")
    ax.set_ylabel("variance component")
    ax.legend(fontsize=6.3, loc="center left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_components.pdf"), bbox_inches="tight")
    plt.close(fig)


def _panel(ax, r, title):
    feats = r["features"]; names = [f["feature"] for f in feats]
    I2 = np.array([f["I2"] for f in feats])
    lo = np.array([f["I2lo"] for f in feats])
    hi = np.array([f["I2hi"] for f in feats])
    naive = np.array([f["naive_norm"] for f in feats])
    inj = np.array([f["injected"] for f in feats])
    flag = np.array([f.get("flag_cal", f["flag"]) for f in feats])
    x = np.arange(len(names))
    ax.bar(x, naive, width=0.6, color="0.85", edgecolor="0.6", linewidth=0.4,
           zorder=1)
    yerr = np.vstack([I2 - lo, hi - I2])
    for i in range(len(x)):
        if inj[i]:
            fmt, c, mfc = "D", FS.TRUTH, FS.TRUTH
        elif flag[i]:
            fmt, c, mfc = "o", FS.ACCENT, FS.ACCENT
        else:
            fmt, c, mfc = "o", FS.NULL, "white"
        ax.errorbar(x[i], I2[i], yerr=yerr[:, i:i + 1], fmt=fmt, ms=4.5,
                    color=c, markerfacecolor=mfc, markeredgecolor=c,
                    ecolor=c, elinewidth=1.0, capsize=2, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=6)
    ax.set_ylim(0, 1.02); ax.set_title(title); ax.set_ylabel(r"$\hat I^2_j$")


def fig_robustness():
    cg = json.load(open(os.path.join(RES, "real_credit-g_kernelshap.json")))
    ap = json.load(open(os.path.join(RES, "real_adult_permutation.json")))
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.7))
    _panel(ax[0], cg, "(a) credit-g, $K{=}6$, KernelSHAP")
    _panel(ax[1], ap, "(b) Adult, $K{=}8$, permutation")
    handles = [
        Line2D([0], [0], marker="D", ls="none", color=FS.TRUTH,
               label="injected shift (ground truth)", ms=5),
        Line2D([0], [0], marker="o", ls="none", color=FS.ACCENT,
               label=r"flagged ($p_{\mathrm{adj}}\leq 0.05$)", ms=5),
        Line2D([0], [0], marker="o", ls="none", markerfacecolor="white",
               markeredgecolor=FS.NULL, color=FS.NULL, label="not flagged",
               ms=5),
    ]
    fig.legend(handles=handles, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.04), fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_robustness.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_noniid():
    o = json.load(open(os.path.join(RES, "noniid.json")))
    labels = list(o.keys()); x = np.arange(len(labels))
    fed = [o[k]["fed_auroc"] for k in labels]
    nai = [o[k]["naive_auroc"] for k in labels]
    fse = [o[k].get("fed_auroc_se", 0.0) for k in labels]
    nse = [o[k].get("naive_auroc_se", 0.0) for k in labels]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.errorbar(x, fed, yerr=fse, fmt="o-", color=FS.ACCENT, capsize=2,
                elinewidth=0.7, label="FedHetX")
    ax.errorbar(x, nai, yerr=nse, fmt="s--", color=FS.BASE, capsize=2,
                elinewidth=0.7, label="naive")
    ax.axhline(0.5, ls=":", lw=0.7, color="0.3")
    ax.set_xticks(x)
    ax.set_xticklabels(["balanced", "mild", "strong", "extreme"], fontsize=7)
    ax.set_xlabel("client-size imbalance (non-IID severity)")
    ax.set_ylabel("detection AUROC"); ax.set_ylim(0.5, 0.95)
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_noniid.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_nonident(); fig_ksweep(); fig_calibration(); fig_components()
    fig_robustness(); fig_noniid()
    print("deep figures written:",
          [f for f in sorted(os.listdir(FIG)) if f.startswith("fig")])
