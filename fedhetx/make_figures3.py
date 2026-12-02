"""
Calibration, compute-matched and effect-size figures.

  fig_nullcal   : realised size of the heterogeneity test under tau^2 = 0,
                  chi^2 reference vs parametric-bootstrap calibrated reference
  fig_cost      : compute-matched detection frontier -- AUROC against the number
                  of explainer evaluations each client actually pays for
  fig_effect    : detection power on Adult as a function of injected shift
                  magnitude (skipped if the sweep has not been run)
  fig_revision  : the two panels the main text carries (nullcal + cost)

Built only from results/*.json.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import fig_style as FS

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figs")


def _load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def _panel_nullcal(ax, nc):
    """Realised size at nominal 5%, chi^2 vs calibrated, across K."""
    rows = nc["size"]
    budgets = sorted({(r["R"], r["B"]) for r in rows})
    styles = {budgets[0]: ("-", "o"), budgets[-1]: ("--", "s")}
    for (R, B) in budgets:
        sel = sorted([r for r in rows if (r["R"], r["B"]) == (R, B)],
                     key=lambda r: r["K"])
        Ks = [r["K"] for r in sel]
        ls, mk = styles.get((R, B), ("-", "^"))
        ax.plot(Ks, [100 * r["size_chi2"] for r in sel], ls, marker=mk,
                color=FS.BASE, lw=1.0, ms=3,
                label=rf"$\chi^2$, $({R},{B})$")
        ax.plot(Ks, [100 * r["size_calibrated"] for r in sel], ls, marker=mk,
                color=FS.ACCENT, lw=1.0, ms=3,
                label=rf"calib., $({R},{B})$")
    ax.axhline(5, ls=":", lw=0.8, color="black")
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 50]); ax.set_xticklabels([5, 10, 20, 50])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())  # newer matplotlib labels log minor ticks
    ax.set_xlabel("number of clients $K$")
    ax.set_ylabel("rejection rate (%)")
    ax.set_title(r"(a) size under $\tau^2=0$")
    ax.set_ylim(0, 66)
    ax.legend(fontsize=6, loc="upper left", frameon=False, handlelength=1.8,
              labelspacing=0.2, title="reference, $(R,B)$", title_fontsize=6)


def _panel_cost(ax, cm):
    rows = cm["rows"]
    x = np.array([r["budget"] for r in rows], dtype=float)
    for key, lab, c, mk, ls in [
            ("naive", "naive", FS.BASE, "s", "--"),
            ("fedshap", "Fed-SHAP avg.", FS.NULL, "v", ":"),
            ("size", "size regr.", FS.BASE_LT, "^", "-."),
            ("fedhetx", "FedHetX", FS.ACCENT, "o", "-")]:
        y = np.array([r[f"auroc_{key}"] for r in rows])
        e = np.array([r[f"auroc_se_{key}"] for r in rows])
        m = np.array([r.get("fedhetx_defined", True) if key == "fedhetx"
                      else True for r in rows])
        ax.errorbar(x[m], y[m], yerr=e[m], marker=mk, ls=ls, color=c, lw=1.2,
                    ms=3, capsize=1.5, elinewidth=0.7, label=lab)
    ax.set_xscale("log")
    ax.set_xticks(x); ax.set_xticklabels([int(v) for v in x])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.tick_params(axis="x", labelsize=6)
    ax.set_xlabel("evaluations per client")
    ax.set_ylabel("AUROC")
    ax.set_title("(b) matched compute")
    ax.set_ylim(0.58, 1.10); ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.legend(fontsize=6, loc="upper center", frameon=False, ncol=2, handlelength=1.6,
              columnspacing=0.7, labelspacing=0.2, borderaxespad=0.1)


def fig_revision():
    nc = _load("null_calibration.json")
    rv = _load("revision_experiments.json")
    if nc is None or rv is None:
        print("skip fig_revision"); return
    # drawn at printed (one-column) size so the text is not scaled down
    with plt.rc_context({"axes.titlesize": 7.5, "axes.labelsize": 7, "axes.titlepad": 3,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "axes.labelpad": 1.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5}):
        fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.72))
        _panel_nullcal(ax[0], nc)
        _panel_cost(ax[1], rv["compute_matched"])
        fig.tight_layout(pad=0.2, w_pad=0.8)
        fig.savefig(os.path.join(FIG, "fig_revision.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote figs/fig_revision.pdf")


def fig_effect():
    es = _load("effect_size_adult.json")
    if es is None:
        print("skip fig_effect (sweep not run)"); return
    s = es["summary"]
    x = [r["scale"] for r in s]
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ax.plot(x, [r["detect_rate_injected"] for r in s], "o-", color=FS.ACCENT,
            lw=1.3, ms=4, label="injected features")
    ax.plot(x, [r["flag_rate_noninjected"] for r in s], "s--", color=FS.BASE,
            lw=1.2, ms=4, label="non-injected features")
    ax.axvline(1.8, ls=":", lw=0.8, color="0.4")
    ax.text(1.81, 0.05, "main audit\n(1.8x)", fontsize=5.5, color="0.4")
    ax.set_xlabel(r"injected covariate-shift magnitude ($\times$)")
    ax.set_ylabel("flag rate (calibrated BH)")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(fontsize=6, loc="upper left", frameon=False)  # center right sat on the 1.8x line
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_effect.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote figs/fig_effect.pdf")


def fig_dp():
    rv = _load("revision_experiments.json")
    if rv is None or "dp_utility" not in rv:
        print("skip fig_dp"); return
    rows = rv["dp_utility"]["rows"]
    x = [r["noise_ratio"] for r in rows]
    y = [r["auroc"] for r in rows]
    e = [r["auroc_se"] for r in rows]
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ax.errorbar(x, y, yerr=e, marker="o", color=FS.ACCENT, lw=1.3, ms=4,
                capsize=2, elinewidth=0.7)
    ax.axhline(0.5, ls=":", lw=0.7, color="0.3")
    ax.set_xlabel(r"DP noise $\nu_k$ as a multiple of $\bar v$")
    ax.set_ylabel("detection AUROC")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_dp.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote figs/fig_dp.pdf")


if __name__ == "__main__":
    fig_revision(); fig_effect(); fig_dp()
