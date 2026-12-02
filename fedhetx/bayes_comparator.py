"""
External comparator for Q1: Bayesian random-effects meta-analysis.

Addresses the "all baselines are self-built" criticism: this is the standard
Bayesian formulation of the SAME model (y_k ~ N(mu, tau2 + v_k)) used across
the meta-analysis literature -- e.g. Chung, Rabe-Hesketh & Choi (2013),
"Avoiding zero between-study variance estimates in random-effects
meta-analysis", Stat Med; Rukhin (2013), JRSS-C. It is not our construction.

Implementation: mu is given a flat prior and marginalised analytically, which
makes the marginal log-likelihood of tau2 identical to the REML objective; a
weakly-informative half-normal prior is placed on tau; the posterior over tau2
is computed by 1-D grid quadrature (no MCMC, deterministic, fast). We report
the posterior mean of tau2, which never truncates to zero -- the pathology Q2
documents for DL at small K.

Runs the EXACT Q1 protocol from run_experiments.py (same config, same seed,
same simulated federations) with the Bayes estimator added, so rows are
directly comparable to results/q1.json. Also reports the paired test vs REML.

Writes results/q1_bayes.json.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E
from run_experiments import (simulate_federation, draw_feature_noise,
                             naive_dispersion_tau2, size_regression_tau2)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def _marginal_loglik(tau2, y, v):
    """log p(y | tau2) with mu integrated out under a flat prior (= REML core)."""
    w = 1.0 / (tau2 + v)
    mu_hat = np.sum(w * y) / np.sum(w)
    return -0.5 * (np.sum(np.log(tau2 + v)) + np.log(np.sum(w))
                   + np.sum(w * (y - mu_hat) ** 2))


def bayes_tau2(y, v, prior_tau_scale=0.5, grid_size=400):
    """
    Posterior mean of tau2 under tau ~ HalfNormal(prior_tau_scale), flat mu.
    Grid quadrature on tau in [0, tau_max]; tau_max adapts to the data scale.
    """
    y = np.asarray(y, float); v = np.asarray(v, float)
    tau_max = max(3.0 * np.std(y, ddof=1), 5.0 * prior_tau_scale, 1e-3)
    tau = np.linspace(1e-6, tau_max, grid_size)
    logp = np.array([_marginal_loglik(t * t, y, v) for t in tau])
    logp += stats.halfnorm.logpdf(tau, scale=prior_tau_scale)
    logp -= logp.max()
    w = np.exp(logp)
    w /= np.trapz(w, tau)
    return float(np.trapz(w * tau ** 2, tau))


def experiment_Q1_bayes(reps=400, K=20, d=20, n_hetero=6,
                        tau2_level=0.05, sigma2_base=30.0, omega2_base=2.0,
                        noise_spread=12.0, m=200,
                        R=5, B=20, n_range=(200, 20000), seed=1):
    """Same protocol, config and seed as run_experiments.experiment_Q1."""
    rng = np.random.default_rng(seed)
    methods = ["Naive dispersion", "Size regression",
               "FedHetX-DL", "FedHetX-REML", "Bayes (post. mean)", "Oracle v_k"]
    bias = {mth: [] for mth in methods}
    rmse = {mth: [] for mth in methods}
    auroc = {mth: [] for mth in methods}

    for rep in range(reps):
        tau2_vec = np.zeros(d)
        S = rng.choice(d, size=n_hetero, replace=False)
        tau2_vec[S] = tau2_level
        labels = (tau2_vec > 0).astype(int)
        mu_vec = rng.uniform(-1.0, 1.0, size=d)
        sigma2_vec, omega2_vec = draw_feature_noise(
            d, sigma2_base, omega2_base, noise_spread, rng)

        Y, Vhat, Vtrue, n = simulate_federation(
            K, tau2_vec, mu_vec, sigma2_vec, omega2_vec, m, R, B, n_range, rng)

        est = {mth: np.zeros(d) for mth in methods}
        score = {mth: np.zeros(d) for mth in methods}
        for j in range(d):
            y, vh, vt = Y[:, j], Vhat[:, j], Vtrue[:, j]
            est["Naive dispersion"][j] = naive_dispersion_tau2(y, vh)
            est["Size regression"][j] = size_regression_tau2(y, vh, n)
            est["FedHetX-DL"][j] = E.dl_tau2(y, vh)
            est["FedHetX-REML"][j] = E.reml_tau2(y, vh)
            est["Bayes (post. mean)"][j] = bayes_tau2(y, vh)
            est["Oracle v_k"][j] = E.reml_tau2(y, vt)
            _, _, pQ = E.cochran_Q(y, vh)
            for mth in methods:
                score[mth][j] = est[mth][j]
            score["FedHetX-DL"][j] = -np.log(max(pQ, 1e-12))

        for mth in methods:
            err = est[mth][S] - tau2_level
            bias[mth].append(err.mean())
            rmse[mth].append(np.sqrt((err ** 2).mean()))
            try:
                auroc[mth].append(roc_auc_score(labels, score[mth]))
            except ValueError:
                auroc[mth].append(np.nan)
        if (rep + 1) % 50 == 0:
            print(f"  rep {rep+1}/{reps}", flush=True)

    rows = {}
    for mth in methods:
        rows[mth] = dict(
            bias=float(np.mean(bias[mth])),
            bias_sd=float(np.std(bias[mth])),
            rmse=float(np.mean(rmse[mth])),
            rmse_sd=float(np.std(rmse[mth])),
            auroc=float(np.nanmean(auroc[mth])),
            auroc_sd=float(np.nanstd(auroc[mth])),
        )

    # paired comparisons Bayes vs REML on the same reps
    paired = {}
    for metric, dat in [("rmse", rmse), ("bias", bias), ("auroc", auroc)]:
        a = np.asarray(dat["Bayes (post. mean)"], float)
        b = np.asarray(dat["FedHetX-REML"], float)
        ok = ~(np.isnan(a) | np.isnan(b))
        t, p = stats.ttest_rel(a[ok], b[ok])
        paired[metric] = dict(t=float(t), p=float(p),
                              mean_diff=float((a[ok] - b[ok]).mean()))

    return dict(config=dict(reps=reps, K=K, d=d, n_hetero=n_hetero,
                            tau2_level=tau2_level, sigma2_base=sigma2_base,
                            omega2_base=omega2_base, noise_spread=noise_spread,
                            m=m, R=R, B=B, n_range=n_range,
                            prior="tau ~ HalfNormal(0.5), mu flat, grid=400"),
                rows=rows, paired_bayes_vs_reml=paired)


if __name__ == "__main__":
    res = experiment_Q1_bayes()
    json.dump(res, open(os.path.join(RES, "q1_bayes.json"), "w"), indent=2)
    print(f"\n{'method':22s} {'bias':>9s} {'rmse':>9s} {'auroc':>7s}")
    for mth, r in res["rows"].items():
        print(f"{mth:22s} {r['bias']:>+9.4f} {r['rmse']:>9.4f} "
              f"{r['auroc']:>7.3f}")
    print("\npaired Bayes vs REML:",
          json.dumps(res["paired_bayes_vs_reml"], indent=2))
