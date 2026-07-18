"""
Fair follow-up to the Heart (K=4) negative result: Adult-by-occupation, K=10,
NO injection. Does FedHetX I2 track the near-oracle true attribution heterogeneity
better than naive dispersion when K is in the paper's comfort zone?

For every feature:
  * oracle theta_k per site at a large SHAP budget (low explainer noise) -> the
    between-site SD of theta_k is the TRUE attribution heterogeneity (no injection);
  * FedHetX at the cheap operating budget -> I2;
  * naive cross-site dispersion.
Report Spearman(I2, oracle_SD) vs Spearman(naive, oracle_SD), averaged over seeds.
Output: results/adult_natural.json
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
import shap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_data_experiment as RD
import estimators as E


def run(K_max=10, per_client=25, background=30, nsamples=100, R=5, B=10,
        oracle_per=200, oracle_R=3, seed=0):
    rng = np.random.default_rng(seed)
    X, y, occ = RD.load_adult()
    d = len(RD.FEATURES)
    hp = dict(max_depth=4, max_iter=150, learning_rate=0.1, random_state=0)
    model = HistGradientBoostingClassifier(**hp).fit(X.values, y)
    f = lambda A: model.predict_proba(A)[:, 1]
    bg = rng.choice(len(X), size=background, replace=False)
    explainer = shap.KernelExplainer(f, X.values[bg])
    clients = list(occ.value_counts().index[:K_max])

    Y = np.zeros((len(clients), d)); Vhat = np.zeros((len(clients), d))
    Theta = np.zeros((len(clients), d))
    t0 = time.time()
    for ci, c in enumerate(clients):
        base = X.values[occ.values == c]
        take = min(per_client, len(base))
        idx = rng.choice(len(base), size=take, replace=False)
        Xexp = base[idx]                      # NO shift -- natural only
        reseed = np.array([RD.mean_abs_shap(explainer, Xexp, nsamples, seed=1000*ci+r)
                           for r in range(R)])
        phibar = reseed.mean(axis=0); omega_hat = reseed.var(axis=0, ddof=1)
        boots = np.array([RD.mean_abs_shap(explainer, base[rng.choice(len(base), take, replace=True)],
                                           nsamples, seed=7000*ci+b) for b in range(B)])
        total_hat = boots.var(axis=0, ddof=1)
        Vhat[ci] = np.maximum(np.maximum(0.0, total_hat - omega_hat) + omega_hat/R, 1e-12)
        Y[ci] = phibar
        otake = min(oracle_per, len(base))
        oidx = rng.choice(len(base), size=otake, replace=False)
        Theta[ci] = np.array([RD.mean_abs_shap(explainer, base[oidx], nsamples, seed=9000*ci+r)
                              for r in range(oracle_R)]).mean(axis=0)
        print(f"  {c:20s} ({time.time()-t0:.0f}s)", flush=True)

    feats = []
    for j in range(d):
        yj, vj = Y[:, j], Vhat[:, j]
        t2 = E.reml_tau2(yj, vj); vbar = float(np.mean(vj))
        I2 = t2/(t2+vbar) if t2+vbar > 0 else 0.0
        feats.append(dict(feature=RD.FEATURES[j], I2=float(I2),
                          naive=float(np.std(yj, ddof=1)),
                          oracle_theta_sd=float(np.std(Theta[:, j], ddof=1))))
    I2v = np.array([f_["I2"] for f_ in feats])
    nav = np.array([f_["naive"] for f_ in feats])
    thv = np.array([f_["oracle_theta_sd"] for f_ in feats])
    corr = dict(I2_vs_oracle=float(stats.spearmanr(I2v, thv)[0]),
                naive_vs_oracle=float(stats.spearmanr(nav, thv)[0]))
    return dict(config=dict(dataset="adult-occupation-natural", K=len(clients),
                            injection="NONE", R=R, B=B, per_client=per_client),
                features=feats, tracking_spearman=corr, runtime_s=time.time()-t0)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    n = 5
    runs = [run(seed=s) for s in range(n)]
    keys = list(runs[0]["tracking_spearman"].keys())
    agg = {k: np.array([r["tracking_spearman"][k] for r in runs]) for k in keys}
    res = runs[0]
    res["multiseed"] = dict(n_seeds=n,
        mean={k: float(np.nanmean(v)) for k, v in agg.items()},
        sd={k: float(np.nanstd(v)) for k, v in agg.items()})
    json.dump(res, open(os.path.join(here, "..", "results", "adult_natural.json"), "w"), indent=2)
    print("\n=== Adult-by-occupation, K=10, NO injection (natural heterogeneity) ===")
    for k in agg:
        print(f"  {k:22s}: {np.nanmean(agg[k]):+.3f} +/- {np.nanstd(agg[k]):.3f}")
