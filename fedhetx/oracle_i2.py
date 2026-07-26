"""
FAIR real-data test: compare FedHetX I2 against a TRUE oracle I2 (not a magnitude).

My earlier natural-data test compared FedHetX I2 (a signal FRACTION,
tau2/(tau2+vbar)) against the between-site theta spread (a MAGNITUDE, ~sqrt(tau2)).
That is not a fair target: I2 is deliberately confounded by vbar. The correct
ground truth is the oracle I2 itself:

    oracle I2_j = tau2_true_j / (tau2_true_j + vbar_true_j)

We estimate both ingredients with near-oracle precision on real data (no injection):

  * theta_{k,j}: mean|SHAP| over a LARGE per-site sample, averaged over several
    reseeds -> near-noiseless per-site true attribution.
    tau2_true_j = between-site variance of theta_{k,j}, debiased by subtracting the
    residual oracle-estimator variance.

  * vbar_true_j: the ACTUAL sampling+explainer variance of the audit's reported
    summary phi_bar_k at the audit budget, measured by drawing T independent
    phi_bar_k (each = fresh per_client-instance sample + R reseeds) and taking their
    variance across replicates, then averaging over sites.

Then we ask: does FedHetX I2 rank features by oracle I2 better than naive dispersion
does? And is FedHetX I2 numerically close to oracle I2? This is the fair question.

Output: results/oracle_i2_<dataset>.json
"""
from __future__ import annotations
import os, sys, json, time, argparse
import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
import shap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_data_experiment as RD
import estimators as E


def build_adult(seed):
    rng = np.random.default_rng(seed)
    X, y, occ = RD.load_adult()
    hp = dict(max_depth=4, max_iter=150, learning_rate=0.1, random_state=0)
    model = HistGradientBoostingClassifier(**hp).fit(X.values, y)
    f = lambda A: model.predict_proba(A)[:, 1]
    bg = rng.choice(len(X), size=30, replace=False)
    explainer = shap.KernelExplainer(f, X.values[bg])
    clients = list(occ.value_counts().index[:10])
    sites = {c: X.values[occ.values == c] for c in clients}
    return explainer, sites, RD.FEATURES, rng


def run(seed=0, per_client=25, nsamples=100, R=5, B=10,
        oracle_per=300, oracle_R=4, T_v=25):
    explainer, sites, FEATURES, rng = build_adult(seed)
    d = len(FEATURES)
    clients = list(sites.keys())
    K = len(clients)

    # ---- near-oracle theta_k and its residual noise floor ----
    Theta = np.zeros((K, d)); Theta_noise = np.zeros((K, d))
    # ---- true v_{k} at the AUDIT budget, and the audit's own estimates ----
    Vtrue = np.zeros((K, d))
    Y = np.zeros((K, d)); Vhat = np.zeros((K, d))
    t0 = time.time()
    for ci, c in enumerate(clients):
        base = sites[c]
        # (a) near-oracle theta: large sample, several reseeds
        otake = min(oracle_per, len(base))
        oidx = rng.choice(len(base), size=otake, replace=False)
        oruns = np.array([RD.mean_abs_shap(explainer, base[oidx], nsamples, seed=9000*ci+r)
                          for r in range(oracle_R)])
        Theta[ci] = oruns.mean(axis=0)
        Theta_noise[ci] = oruns.var(axis=0, ddof=1) / oracle_R   # var of the mean

        # (b) true v at audit budget: T independent phi_bar (fresh sample + R reseeds)
        phibars = []
        for t in range(T_v):
            take = min(per_client, len(base))
            idx = rng.choice(len(base), size=take, replace=False)
            reseed = np.array([RD.mean_abs_shap(explainer, base[idx], nsamples,
                                                seed=20000*ci + 100*t + r) for r in range(R)])
            phibars.append(reseed.mean(axis=0))
        phibars = np.array(phibars)
        Vtrue[ci] = phibars.var(axis=0, ddof=1)                 # true Var(phi_bar_k)

        # (c) the audit's own phi_bar and v_hat (one realisation, cheap budget)
        take = min(per_client, len(base))
        idx = rng.choice(len(base), size=take, replace=False)
        reseed = np.array([RD.mean_abs_shap(explainer, base[idx], nsamples, seed=1000*ci+r)
                           for r in range(R)])
        phibar = reseed.mean(axis=0); omega_hat = reseed.var(axis=0, ddof=1)
        boots = np.array([RD.mean_abs_shap(explainer, base[rng.choice(len(base), take, replace=True)],
                                           nsamples, seed=7000*ci+b) for b in range(B)])
        total_hat = boots.var(axis=0, ddof=1)
        Vhat[ci] = np.maximum(np.maximum(0.0, total_hat - omega_hat) + omega_hat/R, 1e-12)
        Y[ci] = phibar
        print(f"  {c:20s} ({time.time()-t0:.0f}s)", flush=True)

    feats = []
    for j in range(d):
        # oracle tau2: between-site variance of theta minus residual oracle noise
        tau2_true = max(np.var(Theta[:, j], ddof=1) - float(np.mean(Theta_noise[:, j])), 0.0)
        vbar_true = float(np.mean(Vtrue[:, j]))
        oracle_I2 = tau2_true / (tau2_true + vbar_true) if (tau2_true + vbar_true) > 0 else 0.0

        yj, vj = Y[:, j], Vhat[:, j]
        t2_hat = E.reml_tau2(yj, vj); vbar_hat = float(np.mean(vj))
        I2_hat = t2_hat/(t2_hat+vbar_hat) if (t2_hat+vbar_hat) > 0 else 0.0
        naive = float(np.std(yj, ddof=1))
        feats.append(dict(feature=FEATURES[j],
                          oracle_I2=float(oracle_I2), tau2_true=float(tau2_true),
                          vbar_true=vbar_true, I2_hat=float(I2_hat),
                          tau2_hat=float(t2_hat), naive=naive))

    oI2 = np.array([f_["oracle_I2"] for f_ in feats])
    I2h = np.array([f_["I2_hat"] for f_ in feats])
    nav = np.array([f_["naive"] for f_ in feats])
    def sr(a, b): return float(stats.spearmanr(a, b)[0])
    corr = dict(
        FedHetX_I2_vs_oracle_I2=sr(I2h, oI2),
        naive_vs_oracle_I2=sr(nav, oI2),
        mean_abs_I2_error=float(np.mean(np.abs(I2h - oI2))))
    return dict(config=dict(dataset="adult", K=K, injection="NONE",
                            per_client=per_client, R=R, B=B, T_v=T_v,
                            oracle_per=oracle_per, oracle_R=oracle_R, seed=seed),
                features=feats, tracking=corr, runtime_s=time.time()-t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    runs = [run(seed=s) for s in range(a.seeds)]
    keys = list(runs[0]["tracking"].keys())
    agg = {k: np.array([r["tracking"][k] for r in runs]) for k in keys}
    res = runs[-1]
    res["multiseed"] = {k: dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v)))
                        for k, v in agg.items()}
    json.dump(res, open(os.path.join(here, "..", "results", "oracle_i2_adult.json"), "w"), indent=2)
    print("\n=== FAIR test: FedHetX I2 vs TRUE oracle I2 (Adult K=10, no injection) ===")
    for f_ in sorted(res["features"], key=lambda z: -z["oracle_I2"]):
        print(f"  {f_['feature']:16s} oracleI2={f_['oracle_I2']:.3f} "
              f"FedHetX_I2={f_['I2_hat']:.3f} naive={f_['naive']:.4f}")
    print("\nSpearman / error (mean +/- sd over seeds):")
    for k in agg:
        print(f"  {k:26s}: {np.nanmean(agg[k]):+.3f} +/- {np.nanstd(agg[k]):.3f}")
