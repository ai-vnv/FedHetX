"""
Non-IID sweep, joint K x (R,B) grid, compute-matched frontier, bootstrap
consistency and DP utility experiments.

  N1  noniid_sweep          client-size imbalance sweep, with repetition counts
                            and standard errors (the released noniid.json had
                            neither, and no generating script)
  N2  joint_rb_k            the joint K x (R,B) grid that research question Q2
                            actually asks for, for DL / PM / REML
  N3  compute_matched       AUROC against *client explainer evaluations*, so the
                            baselines are given the same compute as FedHetX
  N4  bootstrap_consistency Assumption 2(c) for the mean-ABSOLUTE attribution
                            functional, which is non-differentiable at zero --
                            exactly the regime the paper reports as unstable
  N5  dp_utility            utility cost of releasing a differentially private
                            summary tuple, with the DP noise folded into v_k

Output: results/revision_experiments.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E                                             # noqa: E402
from run_experiments import (simulate_federation, draw_feature_noise,   # noqa: E402
                             naive_dispersion_tau2, size_regression_tau2,
                             fedshap_consensus_tau2)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
os.makedirs(RES, exist_ok=True)


# --------------------------------------------------------------------------- #
#  N1. Non-IID severity sweep (with error bars this time)
# --------------------------------------------------------------------------- #
NONIID_LEVELS = {
    "balanced (2k-2k)": (2000, 2000),
    "mild (1k-8k)": (1000, 8000),
    "strong (200-20k)": (200, 20000),
    "extreme (100-50k)": (100, 50000),
}


def noniid_sweep(levels=None, reps=300, K=20, d=20, n_hetero=6, tau2_level=0.05,
                 sigma2_base=30.0, omega2_base=2.0, noise_spread=12.0, m=200,
                 R=5, B=20, seed=21):
    """
    Sweep client-size imbalance from balanced to extreme.

    `n_range = (lo, hi)` are the endpoints of the log-uniform client-size draw;
    the level names in the paper are defined by exactly these endpoints.
    """
    levels = NONIID_LEVELS if levels is None else levels
    rng = np.random.default_rng(seed)
    out = {}
    for name, n_range in levels.items():
        fa, na, fr = [], [], []
        for _ in range(reps):
            tau2_vec = np.zeros(d)
            S = rng.choice(d, size=n_hetero, replace=False)
            tau2_vec[S] = tau2_level
            labels = (tau2_vec > 0).astype(int)
            mu = rng.uniform(-1, 1, size=d)
            sig, om = draw_feature_noise(d, sigma2_base, omega2_base,
                                         noise_spread, rng)
            Y, Vhat, Vtrue, n = simulate_federation(
                K, tau2_vec, mu, sig, om, m, R, B, n_range, rng)
            fed = np.array([E.reml_tau2(Y[:, j], Vhat[:, j]) for j in range(d)])
            nai = np.array([naive_dispersion_tau2(Y[:, j], Vhat[:, j])
                            for j in range(d)])
            fa.append(roc_auc_score(labels, fed))
            na.append(roc_auc_score(labels, nai))
            fr.append(np.sqrt(np.mean((fed[S] - tau2_level) ** 2)))
        out[name] = dict(
            n_range=list(n_range), reps=reps,
            fed_auroc=float(np.mean(fa)), fed_auroc_se=float(np.std(fa) / np.sqrt(reps)),
            naive_auroc=float(np.mean(na)), naive_auroc_se=float(np.std(na) / np.sqrt(reps)),
            fed_rmse=float(np.mean(fr)), fed_rmse_se=float(np.std(fr) / np.sqrt(reps)))
        print(f"  {name}: fed {out[name]['fed_auroc']:.3f} "
              f"naive {out[name]['naive_auroc']:.3f}", flush=True)
    return out


# --------------------------------------------------------------------------- #
#  N2. The joint K x (R,B) grid promised by Q2
# --------------------------------------------------------------------------- #
def joint_rb_k(Ks=(5, 10, 20, 50), RBs=((2, 4), (3, 6), (5, 10), (10, 20)),
               reps=600, tau2_true=0.05, sigma2_base=30.0, omega2_base=2.0,
               m=200, n_range=(200, 20000), seed=22):
    """
    Bias of DL / PM / REML over the full K x (R,B) grid.

    The point of the grid is the interaction: if the plug-in bias factorises as
    c(K)/min(R,B), then |bias| * min(R,B) is constant along each row and the
    only K-dependence is in the constant.
    """
    rng = np.random.default_rng(seed)
    ests = ("DL", "PM", "REML")
    rows = []
    for K in Ks:
        for (R, B) in RBs:
            acc = {e: [] for e in ests}
            for _ in range(reps):
                mu = float(rng.uniform(-1, 1))
                Y, Vhat, Vtrue, n = simulate_federation(
                    K, np.array([tau2_true]), np.array([mu]),
                    np.array([sigma2_base]), np.array([omega2_base]),
                    m, R, B, n_range, rng)
                y, vh = Y[:, 0], Vhat[:, 0]
                for e in ests:
                    acc[e].append(E.ESTIMATORS[e](y, vh) - tau2_true)
            row = dict(K=K, R=R, B=B, min_rb=min(R, B), reps=reps)
            for e in ests:
                b = np.array(acc[e])
                row[f"bias_{e}"] = float(b.mean())
                row[f"bias_se_{e}"] = float(b.std() / np.sqrt(reps))
                row[f"prod_{e}"] = float(abs(b.mean()) * min(R, B))
            rows.append(row)
            print(f"  K={K} (R,B)=({R},{B}): "
                  + " ".join(f"{e}={row['bias_'+e]:+.4f}" for e in ests),
                  flush=True)
    return dict(rows=rows, config=dict(Ks=list(Ks), RBs=[list(x) for x in RBs],
                                       reps=reps, tau2_true=tau2_true))


# --------------------------------------------------------------------------- #
#  N3. Compute-matched comparison
# --------------------------------------------------------------------------- #
def _client_budgeted(theta_k, n_k, sigma2, omega2, m, budget, rng):
    """
    Simulate one client under a *fixed* total budget of explainer evaluations.

    Returns the quantities each method gets to use:
      phibar_pool : mean of `budget` reseeded runs on the client's own data
                    (what naive dispersion / size regression get for their money)
      phibar_fed, vhat_fed : the FedHetX summary from R = budget/3 reseeds and
                    B = 2*budget/3 bootstraps (the paper always uses B = 2R)
    """
    v_samp = sigma2 / n_k
    v_expl = omega2 / m
    eps_real = rng.normal(0.0, np.sqrt(v_samp))
    phibar_inf = theta_k + eps_real

    # baseline: spend the whole budget on reseeds of the real dataset
    pool = phibar_inf + rng.normal(0.0, np.sqrt(v_expl), size=budget)
    phibar_pool = pool.mean()

    # FedHetX: split the same budget as R + B with B = 2R
    R = max(2, budget // 3)
    B = max(2, budget - R)
    # FedHetX cannot run below R = B = 2, i.e. 4 evaluations; at smaller budgets
    # only the single-pass baselines are defined and we report them alone.
    reseed = phibar_inf + rng.normal(0.0, np.sqrt(v_expl), size=R)
    phibar_fed = reseed.mean()
    omega_hat = reseed.var(ddof=1)
    boot = theta_k + rng.normal(0.0, np.sqrt(v_samp), size=B) \
        + rng.normal(0.0, np.sqrt(v_expl), size=B)
    total_hat = boot.var(ddof=1)
    vhat = max(max(0.0, total_hat - omega_hat) + omega_hat / R, 1e-8)
    return phibar_pool, phibar_fed, vhat, R, B


def compute_matched(budgets=(1, 4, 6, 9, 15, 30, 60), reps=300, K=20, d=20,
                    n_hetero=6, tau2_level=0.05, sigma2_base=30.0,
                    omega2_base=2.0, noise_spread=12.0, m=200,
                    n_range=(200, 20000), seed=23):
    """
    AUROC as a function of the client explainer budget, with every method
    charged the same number of explainer evaluations.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for budget in budgets:
        auc = {"naive": [], "fedshap": [], "size": [], "fedhetx": []}
        for _ in range(reps):
            tau2_vec = np.zeros(d)
            S = rng.choice(d, size=n_hetero, replace=False)
            tau2_vec[S] = tau2_level
            labels = (tau2_vec > 0).astype(int)
            mu_vec = rng.uniform(-1, 1, size=d)
            sig, om = draw_feature_noise(d, sigma2_base, omega2_base,
                                         noise_spread, rng)
            n = np.exp(rng.uniform(np.log(n_range[0]), np.log(n_range[1]), size=K))
            Yp = np.zeros((K, d)); Yf = np.zeros((K, d)); Vf = np.zeros((K, d))
            for k in range(K):
                theta_k = mu_vec + rng.normal(0.0, np.sqrt(tau2_vec))
                for j in range(d):
                    yp, yf, vf, R, B = _client_budgeted(
                        theta_k[j], n[k], sig[j], om[j], m, budget, rng)
                    Yp[k, j] = yp; Yf[k, j] = yf; Vf[k, j] = vf
            nv = np.array([naive_dispersion_tau2(Yp[:, j], None) for j in range(d)])
            fs = np.array([fedshap_consensus_tau2(Yp[:, j], None, n) for j in range(d)])
            sz = np.array([size_regression_tau2(Yp[:, j], None, n) for j in range(d)])
            fx = np.array([E.reml_tau2(Yf[:, j], Vf[:, j]) for j in range(d)])
            auc["naive"].append(roc_auc_score(labels, nv))
            auc["fedshap"].append(roc_auc_score(labels, fs))
            auc["size"].append(roc_auc_score(labels, sz))
            auc["fedhetx"].append(roc_auc_score(labels, fx))
        _R = max(2, budget // 3); _B = max(2, budget - _R)
        row = dict(budget=budget, reps=reps, R=_R, B=_B,
                   fedhetx_evaluations=_R + _B,
                   fedhetx_defined=bool(budget >= 4))
        for name, a in auc.items():
            row[f"auroc_{name}"] = float(np.mean(a))
            row[f"auroc_se_{name}"] = float(np.std(a) / np.sqrt(reps))
        rows.append(row)
        print(f"  budget={budget}: naive {row['auroc_naive']:.3f} "
              f"fedshap {row['auroc_fedshap']:.3f} "
              f"size {row['auroc_size']:.3f} fedhetx {row['auroc_fedhetx']:.3f}",
              flush=True)
    return dict(rows=rows, config=dict(K=K, d=d, n_hetero=n_hetero,
                                       tau2_level=tau2_level, reps=reps))


# --------------------------------------------------------------------------- #
#  N4. Is the bootstrap consistent for the mean-ABSOLUTE statistic near zero?
# --------------------------------------------------------------------------- #
def bootstrap_consistency(ratios=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0), n=25,
                          n_datasets=400, n_true=20000, Bs=(6, 10, 60),
                          seed=24):
    """
    Assumption 2(c) says the nonparametric bootstrap is consistent for the
    attribution functional. The reported statistic is a mean of ABSOLUTE
    attributions, which is non-differentiable at zero, so the assumption is most
    fragile for features whose true attribution is near zero.

    We check it directly. Per-record attributions are drawn X_i ~ N(mu, 1);
    `ratio` = mu / sd is how far the feature sits from the non-differentiable
    point. The statistic is T = mean_i |X_i| over n = 25 records (the paper's
    per-client explanation count). We compare

        Var_true(T)   estimated from `n_true` independent datasets
        E[Var*(T)]    the bootstrap estimate a client would report, averaged
                      over `n_datasets` datasets at bootstrap budget B

    A ratio E[Var*]/Var_true near 1 means the assumption holds; systematic
    departure at ratio -> 0 would mean the paper's estimand should be the
    SIGNED attribution. The signed mean is reported alongside as a control.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for r in ratios:
        # ground truth: sampling variance of the two statistics
        Xt = rng.normal(r, 1.0, size=(n_true, n))
        var_abs = float(np.var(np.abs(Xt).mean(axis=1), ddof=1))
        var_sgn = float(np.var(Xt.mean(axis=1), ddof=1))
        row = dict(ratio=r, n=n, var_true_abs=var_abs, var_true_signed=var_sgn,
                   n_datasets=n_datasets, n_true=n_true)
        for B in Bs:
            est_abs, est_sgn = [], []
            for _ in range(n_datasets):
                X = rng.normal(r, 1.0, size=n)
                idx = rng.integers(0, n, size=(B, n))
                boots = X[idx]
                est_abs.append(np.var(np.abs(boots).mean(axis=1), ddof=1))
                est_sgn.append(np.var(boots.mean(axis=1), ddof=1))
            row[f"boot_abs_B{B}"] = float(np.mean(est_abs))
            row[f"ratio_abs_B{B}"] = float(np.mean(est_abs) / var_abs)
            row[f"boot_signed_B{B}"] = float(np.mean(est_sgn))
            row[f"ratio_signed_B{B}"] = float(np.mean(est_sgn) / var_sgn)
        rows.append(row)
        print(f"  mu/sd={r}: |x| ratio "
              + " ".join(f"B={B}:{row[f'ratio_abs_B{B}']:.3f}" for B in Bs),
              flush=True)
    return dict(rows=rows, config=dict(n=n, n_datasets=n_datasets,
                                       n_true=n_true, Bs=list(Bs)))


# --------------------------------------------------------------------------- #
#  N5. Utility cost of a differentially private summary tuple
# --------------------------------------------------------------------------- #
def dp_utility(noise_ratios=(0.0, 0.1, 0.25, 0.5, 1.0, 2.0), reps=300, K=20,
               d=20, n_hetero=6, tau2_level=0.05, sigma2_base=30.0,
               omega2_base=2.0, noise_spread=12.0, m=200, R=5, B=20,
               n_range=(200, 20000), seed=25):
    """
    A client that must release (phibar_k, v_hat_k, n_k) under a Gaussian
    mechanism adds N(0, nu_k) to each coordinate of phibar_k. Because the
    mechanism's variance nu_k is a *public* constant, the honest accounting is
    to add it to the reported within-client variance:

        phibar_k^DP = phibar_k + N(0, nu_k),   v_hat_k^DP = v_hat_k + nu_k.

    The meta-analysis then remains correctly specified -- DP noise is simply one
    more known within-client variance component -- and the entire cost of
    privacy shows up as reduced power. We sweep nu_k as a multiple of the
    typical true within-client variance and report the resulting AUROC.

    Mapping nu to an (epsilon, delta) pair requires a bound on how much one
    record can move a local attribution; we state that dependence in the paper
    rather than asserting a specific epsilon.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for nr in noise_ratios:
        auc, bias = [], []
        for _ in range(reps):
            tau2_vec = np.zeros(d)
            S = rng.choice(d, size=n_hetero, replace=False)
            tau2_vec[S] = tau2_level
            labels = (tau2_vec > 0).astype(int)
            mu_vec = rng.uniform(-1, 1, size=d)
            sig, om = draw_feature_noise(d, sigma2_base, omega2_base,
                                         noise_spread, rng)
            Y, Vhat, Vtrue, n = simulate_federation(
                K, tau2_vec, mu_vec, sig, om, m, R, B, n_range, rng)
            nu = nr * Vtrue.mean(axis=0)                  # per-feature DP scale
            Ydp = Y + rng.normal(0.0, np.sqrt(nu), size=(K, d))
            Vdp = Vhat + nu
            est = np.array([E.reml_tau2(Ydp[:, j], Vdp[:, j]) for j in range(d)])
            auc.append(roc_auc_score(labels, est))
            bias.append(float(np.mean(est[S] - tau2_level)))
        rows.append(dict(noise_ratio=nr, reps=reps,
                         auroc=float(np.mean(auc)),
                         auroc_se=float(np.std(auc) / np.sqrt(reps)),
                         bias=float(np.mean(bias)),
                         bias_se=float(np.std(bias) / np.sqrt(reps))))
        print(f"  nu/vbar={nr}: AUROC {rows[-1]['auroc']:.3f} "
              f"bias {rows[-1]['bias']:+.4f}", flush=True)
    return dict(rows=rows, config=dict(K=K, d=d, R=R, B=B, reps=reps))


if __name__ == "__main__":
    t0 = time.time()
    print("N1 non-IID sweep ..."); n1 = noniid_sweep()
    json.dump(n1, open(os.path.join(RES, "noniid.json"), "w"), indent=2)
    print("N2 joint K x (R,B) grid ..."); n2 = joint_rb_k()
    print("N3 compute-matched frontier ..."); n3 = compute_matched()
    print("N4 bootstrap consistency ..."); n4 = bootstrap_consistency()
    print("N5 DP utility ..."); n5 = dp_utility()
    out = dict(joint_rb_k=n2, compute_matched=n3, bootstrap_consistency=n4,
               dp_utility=n5, noniid=n1, wall_seconds=time.time() - t0)
    json.dump(out, open(os.path.join(RES, "revision_experiments.json"), "w"),
              indent=2)
    print("wrote results/revision_experiments.json in %.0f s"
          % out["wall_seconds"])
