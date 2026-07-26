"""
Pilot: full-covariance between-client heterogeneity (multivariate T), instead
of the paper's per-feature (diagonal-T) analysis.

Why: the paper analyses each feature marginally, so it cannot say whether two
features are heterogeneous TOGETHER (one shifted mechanism) or independently.
A multivariate random-effects model y_k ~ N(mu, T + V_k) with full T captures
that. This is a pilot: unweighted method-of-moments (Chen, Manning & Dupuis
2012, "A multivariate meta-analysis approach...", Stat Med) with PSD
projection -- E[S] = T + mean_k(V_k) for the unweighted client covariance S,
so T_hat = PSD(S - mean(V_k)).

Two parts:
  1. SYNTHETIC validation: plant T with a correlated block (features 0,1 share
     heterogeneity, corr 0.8) using the paper's Definition-1 generative model;
     check T_hat recovers the off-diagonal and the planted variances.
  2. ADULT application: run the paper's real audit once (default config) and
     estimate the heterogeneity correlation between the two injected features
     (both driven by the SAME client-level shift, so they should co-vary).

Reports a trace multivariate I2: tr(T_hat) / (tr(T_hat) + tr(mean V_k)).
Writes results/mv_T_pilot.json.
"""
from __future__ import annotations
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_experiments import fedhetx_client

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def psd_project(A):
    w, V = np.linalg.eigh((A + A.T) / 2)
    return (V * np.maximum(w, 0.0)) @ V.T


def estimate_T(Y, Vhat):
    """Unweighted MoM: S = cov(Y), E[S] = T + mean_k diag(Vhat_k)."""
    S = np.cov(Y.T, ddof=1)
    T = psd_project(S - np.diag(Vhat.mean(axis=0)))
    tr_I2 = float(np.trace(T) / (np.trace(T) + Vhat.mean(axis=0).sum())) \
        if (np.trace(T) + Vhat.mean(axis=0).sum()) > 0 else 0.0
    return T, tr_I2


def het_corr(T, i, j):
    d = np.sqrt(T[i, i] * T[j, j])
    return float(T[i, j] / d) if d > 1e-12 else 0.0


# --------------------------------------------------------------------------- #
#  1. synthetic validation                                                      #
# --------------------------------------------------------------------------- #
def synthetic(reps=200, K=20, d=6, tau2=0.05, rho=0.8,
              sigma2_base=30.0, omega2_base=2.0, m=200, R=5, B=20,
              n_range=(200, 20000), seed=11):
    """Features 0,1 share correlated heterogeneity; 2..d-1 homogeneous."""
    rng = np.random.default_rng(seed)
    T_true = np.zeros((d, d))
    T_true[0, 0] = T_true[1, 1] = tau2
    T_true[0, 1] = T_true[1, 0] = rho * tau2
    L = np.linalg.cholesky(T_true[:2, :2])

    rec_corr, rec_t00, rec_t22, rec_I2 = [], [], [], []
    for _ in range(reps):
        mu = rng.uniform(-1, 1, size=d)
        sig = sigma2_base * np.exp(rng.uniform(0, np.log(12), size=d))
        om = omega2_base * np.exp(rng.uniform(0, np.log(12), size=d))
        n = np.exp(rng.uniform(*np.log(n_range), size=K))
        Y = np.zeros((K, d)); Vh = np.zeros((K, d))
        for k in range(K):
            eta = np.zeros(d)
            eta[:2] = L @ rng.standard_normal(2)      # correlated block
            for j in range(d):
                yk, vk, _ = fedhetx_client(mu[j] + eta[j], n[k], sig[j],
                                           om[j], m, R, B, rng)
                Y[k, j] = yk; Vh[k, j] = vk
        T_hat, trI2 = estimate_T(Y, Vh)
        rec_corr.append(het_corr(T_hat, 0, 1))
        rec_t00.append(T_hat[0, 0]); rec_t22.append(T_hat[2, 2])
        rec_I2.append(trI2)

    return dict(
        config=dict(reps=reps, K=K, d=d, tau2=tau2, rho=rho, m=m, R=R, B=B),
        true=dict(T00=tau2, T01=rho * tau2, corr01=rho, T22=0.0),
        recovered=dict(
            corr01_mean=float(np.mean(rec_corr)),
            corr01_sd=float(np.std(rec_corr)),
            T00_mean=float(np.mean(rec_t00)), T00_sd=float(np.std(rec_t00)),
            T22_mean=float(np.mean(rec_t22)), T22_sd=float(np.std(rec_t22)),
            trace_I2_mean=float(np.mean(rec_I2))))


# --------------------------------------------------------------------------- #
#  2. Adult application                                                         #
# --------------------------------------------------------------------------- #
def adult(seed=0):
    from real_data_experiment import run, FEATURES, SHIFT_FEATURES
    res = run(seed=seed)
    Y = np.array(res["Y"]); Vh = np.array(res["Vhat"])
    T_hat, trI2 = estimate_T(Y, Vh)
    i, j = (FEATURES.index(f) for f in SHIFT_FEATURES)
    pairs = {}
    for a in range(len(FEATURES)):
        for b in range(a + 1, len(FEATURES)):
            c = het_corr(T_hat, a, b)
            if abs(c) > 0.3:
                pairs[f"{FEATURES[a]}~{FEATURES[b]}"] = round(c, 3)
    return dict(config=dict(seed=seed, K=res["config"]["K"],
                            shift_features=SHIFT_FEATURES),
                injected_pair_het_corr=het_corr(T_hat, i, j),
                trace_I2=trI2,
                T_diag={f: float(T_hat[k, k]) for k, f in enumerate(FEATURES)},
                het_corr_above_0p3=pairs)


if __name__ == "__main__":
    print("Synthetic validation...", flush=True)
    syn = synthetic()
    print(json.dumps(syn["recovered"], indent=2))
    print("\nAdult application (one audit run)...", flush=True)
    ad = adult()
    print(json.dumps({k: v for k, v in ad.items() if k != "config"}, indent=2))
    json.dump(dict(synthetic=syn, adult=ad),
              open(os.path.join(RES, "mv_T_pilot.json"), "w"), indent=2)
    print("\nSaved results/mv_T_pilot.json")
