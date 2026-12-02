"""
Publication-quality figures for the FedHetX paper, built ONLY from results/*.json
(the real Monte-Carlo output). No numbers are hand-entered here.
Outputs vector PDFs into ../figs/.  Style rules live in fig_style.py.
"""
import os, json
import numpy as np
import fig_style as FS
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figs")
os.makedirs(FIG, exist_ok=True)

q1 = json.load(open(os.path.join(RES, "q1.json")))
q2 = json.load(open(os.path.join(RES, "q2.json")))
q3 = json.load(open(os.path.join(RES, "q3.json")))


def _audit_markers(ax, x, I2, lo, hi, injected, flagged):
    """Shared marker semantics for real-data audit figures:
    green diamond = injected (ground truth), blue dot = flagged by FedHetX,
    open grey dot = correctly not flagged."""
    yerr = np.vstack([I2 - lo, hi - I2])
    for i in range(len(x)):
        if injected[i]:
            fmt, c, mfc = "D", FS.TRUTH, FS.TRUTH
        elif flagged[i]:
            fmt, c, mfc = "o", FS.ACCENT, FS.ACCENT
        else:
            fmt, c, mfc = "o", FS.NULL, "white"
        ax.errorbar(x[i], I2[i], yerr=yerr[:, i:i + 1], fmt=fmt, ms=4.5,
                    color=c, markerfacecolor=mfc, markeredgecolor=c,
                    ecolor=c, elinewidth=1.0, capsize=2, zorder=3)
    return [
        Line2D([0], [0], marker="D", ls="none", color=FS.TRUTH,
               label="injected shift (ground truth)", ms=5),
        Line2D([0], [0], marker="o", ls="none", color=FS.ACCENT,
               label=r"flagged ($p_{\mathrm{adj}}\leq 0.05$)", ms=5),
        Line2D([0], [0], marker="o", ls="none", markerfacecolor="white",
               markeredgecolor=FS.NULL, color=FS.NULL, label="not flagged", ms=5),
    ]


# ---------- Figure: Q1 recovery (RMSE + AUROC by method) ----------
def fig_recovery():
    order = ["Naive dispersion", "Size regression", "FedHetX-DL",
             "FedHetX-REML", "Oracle v_k"]
    short = ["Naive", "Size reg.", "FedHetX\n-DL", "FedHetX\n-REML", "Oracle"]
    cols = [FS.BASE, FS.BASE_LT, FS.ACCENT_LT, FS.ACCENT, FS.ORACLE_FACE]
    edges = ["black"] * 4 + [FS.ORACLE_EDGE]
    rmse = [q1["rows"][m]["rmse"] for m in order]
    auroc = [q1["rows"][m]["auroc"] for m in order]
    auroc_sd = [q1["rows"][m]["auroc_sd"] for m in order]

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
    x = np.arange(len(order))
    ax[0].bar(x, rmse, color=cols, width=0.7, edgecolor=edges, linewidth=0.5)
    ax[0].set_ylabel(r"RMSE of $\hat\tau^2_j$")
    ax[0].set_xticks(x); ax[0].set_xticklabels(short, fontsize=7)
    ax[0].set_title("(a) estimation error ($\\downarrow$)")

    ax[1].bar(x, auroc, yerr=auroc_sd, color=cols, width=0.7,
              edgecolor=edges, linewidth=0.5, capsize=2,
              error_kw=dict(lw=0.6))
    ax[1].axhline(0.5, ls="--", lw=0.6, color="black")
    ax[1].set_ylabel("detection AUROC")
    ax[1].set_ylim(0.45, 1.0)
    ax[1].set_xticks(x); ax[1].set_xticklabels(short, fontsize=7)
    ax[1].set_title("(b) detection ($\\uparrow$)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_recovery.pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------- Figure: Q2 small-K (truncation + coverage) ----------
def fig_smallK():
    Ks = q2["config"]["Ks"]
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
    reps = q2["config"]["reps"]

    def binom_se(pct):
        p = np.asarray(pct) / 100.0
        return 100.0 * np.sqrt(np.maximum(p * (1 - p), 0) / reps)

    for e, c, mk, ls in [("DL", FS.BASE, "s", "--"),
                         ("PM", FS.NULL, "v", ":"),
                         ("REML", FS.ACCENT, "o", "-")]:
        vals = np.array([q2["trunc"][e][str(k)] for k in Ks])
        ax[0].errorbar(Ks, vals, yerr=binom_se(vals), marker=mk, color=c, ls=ls,
                       label=e, lw=1.2, ms=4, capsize=2, elinewidth=0.7)
    ax[0].set_xlabel("number of clients $K$")
    ax[0].set_ylabel(r"$P(\hat\tau^2_j = 0)$  (%)")
    ax[0].set_xticks(Ks)
    ax[0].set_title("(a) zero-truncation rate")
    ax[0].legend()

    kh = np.array([q2["mu_cover_kh"][str(k)] for k in Ks])
    wa = np.array([q2["mu_cover_wald"][str(k)] for k in Ks])
    ax[1].errorbar(Ks, kh, yerr=binom_se(kh), marker="o", color=FS.ACCENT,
                   label="Knapp--Hartung", lw=1.2, ms=4, capsize=2,
                   elinewidth=0.7)
    ax[1].errorbar(Ks, wa, yerr=binom_se(wa), marker="s", color=FS.BASE,
                   ls="--", label="Wald", lw=1.2, ms=4, capsize=2,
                   elinewidth=0.7)
    ax[1].axhline(95, ls="--", lw=0.6, color="black")
    ax[1].set_xlabel("number of clients $K$")
    ax[1].set_ylabel(r"95% CI coverage of $\mu_j$ (%)")
    ax[1].set_xticks(Ks); ax[1].set_ylim(83, 100)
    ax[1].set_title("(b) interval calibration")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_smallk.pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------- Figure: Q3 per-feature I2 vs naive (synthetic illustration) ------
def fig_i2():
    feats = q3["features"]
    j = np.array([f["j"] for f in feats])
    I2 = np.array([f["I2"] for f in feats])
    lo = np.array([f["I2lo"] for f in feats])
    hi = np.array([f["I2hi"] for f in feats])
    naive = np.array([f["naive_norm"] for f in feats])
    planted = np.array([f["planted"] for f in feats])
    decoy = np.array([f["decoy"] for f in feats])

    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    ax.bar(j, naive, width=0.6, color="0.85", edgecolor="0.6", linewidth=0.4,
           label="naive dispersion (normalised)", zorder=1)
    yerr = np.vstack([I2 - lo, hi - I2])
    for i in range(len(j)):
        if planted[i]:
            fmt, c, mfc = "D", FS.TRUTH, FS.TRUTH
        elif decoy[i]:
            fmt, c, mfc = "s", FS.BASE, FS.BASE
        else:
            fmt, c, mfc = "o", FS.NULL, "white"
        ax.errorbar(j[i], I2[i], yerr=yerr[:, i:i + 1], fmt=fmt, ms=4.5,
                    color=c, markerfacecolor=mfc, markeredgecolor=c,
                    ecolor=c, elinewidth=1.0, capsize=2, zorder=3)
    handles = [
        Line2D([0], [0], marker="D", ls="none", color=FS.TRUTH,
               label="shifted feature (true signal)", ms=5),
        Line2D([0], [0], marker="s", ls="none", color=FS.BASE,
               label="noisy decoy (homogeneous)", ms=5),
        Line2D([0], [0], marker="o", ls="none", markerfacecolor="white",
               markeredgecolor=FS.NULL, color=FS.NULL,
               label="other feature", ms=5),
    ]
    ax.legend(handles=handles, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.01))
    ax.set_xlabel("feature index $j$")
    ax.set_ylabel(r"$\hat I^2_j$ (Q-profile CI)")
    ax.set_xticks(j); ax.set_ylim(0, 1.0)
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
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    have = all(f"bias_{e}" in rows[0] for e in ("DL", "PM", "REML"))
    series = ([("DL", FS.BASE, "s", "--"), ("PM", FS.NULL, "v", ":"),
               ("REML", FS.ACCENT, "o", "-")] if have
              else [(None, FS.ACCENT, "o", "-")])
    for name, c, mk, ls in series:
        key = "abs_bias" if name is None else f"bias_{name}"
        se_key = "bias_se" if name is None else f"bias_se_{name}"
        b = np.abs(np.array([x[key] for x in rows]))
        se = np.array([x.get(se_key, 0.0) for x in rows])
        ax.errorbar(minrb, b, yerr=se, marker=mk, ls=ls, color=c, lw=1.2,
                    ms=4, capsize=2, elinewidth=0.7, label=(name or "REML"))
    ax.set_xscale("log"); ax.set_yscale("log")
    ref0 = np.abs(rows[0].get("bias_DL", rows[0]["abs_bias"]))
    ax.plot(minrb, ref0 * minrb[0] / minrb, "--", color="0.6", lw=0.9,
            label=r"$\propto 1/\min(R,B)$")
    ax.set_xlabel(r"$\min(R,B)$")
    ax.set_ylabel(r"$|\mathrm{bias}(\hat\tau^2_j)|$")
    ax.legend(fontsize=6, frameon=False)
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

    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    ax.bar(x, naive, width=0.6, color="0.85", edgecolor="0.6", linewidth=0.4,
           label="naive dispersion (normalised)", zorder=1)
    handles = _audit_markers(ax, x, I2, lo, hi, inj, flag)
    handles.insert(0, plt.Rectangle((0, 0), 1, 1, facecolor="0.85",
                                    edgecolor="0.6",
                                    label="naive dispersion (norm.)"))
    ax.legend(handles=handles, ncol=4, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), fontsize=6.5,
              handletextpad=0.4, columnspacing=1.0)
    ax.set_ylabel(r"$\hat I^2_j$ (Q-profile CI)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_adult.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    # NOTE: the flagship real-data figure fig_adult.pdf is now generated by
    # make_fig_adult_corrected.py (oracle-I2 vs FedHetX vs naive) -- the old
    # fig_adult() below encoded the retracted seed-0 capital-gain claim and is
    # intentionally NOT called. fig_i2()/fig_recovery() are unused orphans.
    fig_smallK(); fig_rb()
    import runpy, os as _os
    runpy.run_path(_os.path.join(_os.path.dirname(__file__), "make_fig_adult_corrected.py"))
    print("Figures written to", os.path.abspath(FIG))
    for f in sorted(os.listdir(FIG)):
        print("  ", f)
