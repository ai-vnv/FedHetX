"""
Hole 2, done properly: is the nonparametric bootstrap CONSISTENT for the
KernelSHAP mean-absolute-attribution functional that FedHetX would otherwise
bootstrap?

Design (ground truth known by construction):
  - Population: X ~ N(0, Sigma(rho)) in d dims; y ~ Bernoulli(sigmoid(X beta)).
    Some beta_j = 0  => those features have TRUE mean|SHAP| ~ 0 (the |.| kink
    regime, where a bootstrap of a non-smooth functional is suspect).
  - Fixed model f trained once on a large population sample (the "given" global
    model). We study the SAMPLING variability of the statistic
        phi_j(D) = mean_{x in D} | SHAP_j(f, x) |,   |D| = n.
  - TRUE sampling SE: draw M independent datasets D_1..D_M ~ population,
    compute phi_j(D_i); true_SE_j = std_i phi_j(D_i).   (ground truth)
  - BOOTSTRAP SE: from ONE dataset D*, resample with replacement B times,
    boot_SE_j = std_b phi_j(D*^b).
  - Consistency <=> boot_SE_j / true_SE_j -> 1. We report this ratio, split by
    signal features (beta_j != 0) vs null features (beta_j = 0), and sweep rho.

The explainer seed is FIXED across every phi evaluation so that we isolate the
DATA bootstrap (whether resampling data reproduces the true data-sampling SD),
which is exactly what Assumption 2(b) silently requires.
"""
from __future__ import annotations
import os, json, time, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
import shap

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def make_population(d, rho, n_pop, beta, rng):
    # equicorrelation Sigma = (1-rho) I + rho 11^T
    L = np.linalg.cholesky((1 - rho) * np.eye(d) + rho * np.ones((d, d)))
    X = rng.standard_normal((n_pop, d)) @ L.T
    p = 1 / (1 + np.exp(-(X @ beta)))
    y = (rng.random(n_pop) < p).astype(int)
    return X, y


def phi_stat(explainer, X, m, seed):
    np.random.seed(seed)
    sv = explainer.shap_values(X, nsamples=m, silent=True)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    return np.abs(sv).mean(axis=0)      # (d,) mean|SHAP| per feature


def run(rho, d=5, n=80, n_pop=6000, M=30, B=30, m=80, background=25,
        fixed_seed=12345, seed=0):
    rng = np.random.default_rng(seed)
    beta = np.array([2.0, 1.0, 0.0, 0.0, -1.5])[:d]      # features 2,3 are NULL
    Xpop, ypop = make_population(d, rho, n_pop, beta, rng)
    f_model = LogisticRegression(max_iter=500).fit(Xpop, ypop)
    f = lambda A: f_model.predict_proba(A)[:, 1]
    bg = shap.kmeans(Xpop, background)
    explainer = shap.KernelExplainer(f, bg)

    # TRUE sampling SE: M independent datasets
    true_phi = []
    for i in range(M):
        idx = rng.choice(n_pop, size=n, replace=False)
        true_phi.append(phi_stat(explainer, Xpop[idx], m, fixed_seed))
    true_phi = np.array(true_phi)
    true_se = true_phi.std(axis=0, ddof=1)

    # BOOTSTRAP SE from ONE dataset
    Dstar_idx = rng.choice(n_pop, size=n, replace=False)
    Dstar = Xpop[Dstar_idx]
    boot_phi = []
    for b in range(B):
        bi = rng.integers(0, n, size=n)
        boot_phi.append(phi_stat(explainer, Dstar[bi], m, fixed_seed))
    boot_phi = np.array(boot_phi)
    boot_se = boot_phi.std(axis=0, ddof=1)

    null_mask = (beta == 0)
    ratio = boot_se / np.maximum(true_se, 1e-12)
    return dict(rho=rho, beta=beta.tolist(), true_se=true_se.tolist(),
                boot_se=boot_se.tolist(), ratio=ratio.tolist(),
                null_mask=null_mask.tolist(),
                signal_ratio_mean=float(np.mean(ratio[~null_mask])),
                null_ratio_mean=float(np.mean(ratio[null_mask])),
                true_phi_mean=true_phi.mean(axis=0).tolist())


if __name__ == "__main__":
    if "--probe" in sys.argv:
        t0 = time.time(); r = run(0.0, M=4, B=4)
        print("probe ok %.1fs" % (time.time() - t0))
        print("ratio:", np.round(r["ratio"], 2))
        sys.exit()
    out = []
    for rho in (0.0, 0.5, 0.9):
        t0 = time.time()
        r = run(rho)
        out.append(r)
        print(f"rho={rho}: signal bootstrap/true SE ratio={r['signal_ratio_mean']:.2f}  "
              f"null ratio={r['null_ratio_mean']:.2f}  ({time.time()-t0:.1f}s)", flush=True)
        print("   per-feature ratio:", np.round(r["ratio"], 2),
              " (null features:", [i for i, b in enumerate(r["null_mask"]) if b], ")")
    json.dump(dict(runs=out), open(os.path.join(RES, "hole2.json"), "w"), indent=2)
    print("saved results/hole2.json")
