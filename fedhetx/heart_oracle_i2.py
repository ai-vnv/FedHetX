"""
UCI Heart (K=4 hospitals), NO injection: the FAIR signal-fraction test, mirroring
oracle_i2.py (Adult) and bank_oracle_i2.py (Bank). Builds a high-budget reference
signal fraction oracle_I2_j = tau2_true_j / (tau2_true_j + vbar_true_j) by DIRECTLY
measuring both components (theta between-site variance debiased by its oracle noise
floor; true within-site v from T_v independent phi_bar draws), then asks whether
FedHetX I2 ranks features by oracle_I2 better than naive dispersion.

Heart is K=4 -- below the paper's cross-silo floor -- so this is expected to be
underpowered; we run it for completeness and report it honestly, whatever it shows.

Data is read from a local cache (~/.heart_cache) pre-fetched from the UCI archive,
so parallel seed-workers do not each re-download. Reuses heart_experiment for
mean|SHAP|, FEATURES, SITES and the pooled-model recipe.

Output: results/oracle_i2_heart.json
"""
from __future__ import annotations
import os, sys, io, json, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
import shap
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heart_experiment as HE          # SITES, COLS, FEATURES, mean_abs_shap
import estimators as E

CACHE = os.path.expanduser("~/.heart_cache")


def load_sites_cached():
    """Same parsing as heart_experiment.load_sites but from the local cache."""
    frames = {}
    for s in HE.SITES:
        with open(os.path.join(CACHE, f"processed.{s}.data"), "r") as fh:
            raw = fh.read()
        df = pd.read_csv(io.StringIO(raw), header=None, names=HE.COLS, na_values="?")
        df.loc[df["chol"] == 0, "chol"] = np.nan
        df["y"] = (df["num"] > 0).astype(int)
        frames[s] = df
    return frames


def run(seed=0, per_client=40, background=30, nsamples=100, R=5, B=10,
        oracle_per=120, oracle_R=3, T_v=10):
    rng = np.random.default_rng(seed)
    frames = load_sites_cached()
    d = len(HE.FEATURES); K = len(HE.SITES)

    pooled = pd.concat([frames[s][HE.FEATURES] for s in HE.SITES], ignore_index=True)
    medians = pooled.median()
    Xs = {s: frames[s][HE.FEATURES].fillna(medians).astype(float).values for s in HE.SITES}
    ys = {s: frames[s]["y"].values for s in HE.SITES}
    Xpool = np.vstack([Xs[s] for s in HE.SITES]); ypool = np.concatenate([ys[s] for s in HE.SITES])

    model = HistGradientBoostingClassifier(max_depth=3, max_iter=200,
                                           learning_rate=0.08, random_state=0).fit(Xpool, ypool)
    f = lambda A: model.predict_proba(A)[:, 1]
    acc = float(model.score(Xpool, ypool))
    bg_idx = rng.choice(len(Xpool), size=min(background, len(Xpool)), replace=False)
    explainer = shap.KernelExplainer(f, Xpool[bg_idx])

    Y = np.zeros((K, d)); Vhat = np.zeros((K, d))
    Theta = np.zeros((K, d)); Theta_noise = np.zeros((K, d)); Vtrue = np.zeros((K, d))
    for ci, s in enumerate(HE.SITES):
        base = Xs[s]; take = min(per_client, len(base))

        # (a) audit phi_bar / v_hat at the cheap budget
        idx = rng.choice(len(base), size=take, replace=False)
        reseed = np.array([HE.mean_abs_shap(explainer, base[idx], nsamples,
                                            seed=1000 * ci + r + seed * 10000) for r in range(R)])
        phibar = reseed.mean(axis=0); omega_hat = reseed.var(axis=0, ddof=1)
        boots = np.array([HE.mean_abs_shap(explainer, base[rng.choice(len(base), take, replace=True)],
                                           nsamples, seed=7000 * ci + b + seed * 10000) for b in range(B)])
        total_hat = boots.var(axis=0, ddof=1)
        Vhat[ci] = np.maximum(np.maximum(0.0, total_hat - omega_hat) + omega_hat / R, 1e-12)
        Y[ci] = phibar

        # (b) near-oracle theta_k and its residual noise floor
        otake = min(oracle_per, len(base))
        oidx = rng.choice(len(base), size=otake, replace=False)
        oruns = np.array([HE.mean_abs_shap(explainer, base[oidx], nsamples,
                                           seed=9000 * ci + r + seed * 10000) for r in range(oracle_R)])
        Theta[ci] = oruns.mean(axis=0)
        Theta_noise[ci] = oruns.var(axis=0, ddof=1) / oracle_R

        # (c) TRUE within-site variance of phi_bar at the audit budget (T_v draws)
        phibars = []
        for t in range(T_v):
            i2 = rng.choice(len(base), size=take, replace=False)
            rr = np.array([HE.mean_abs_shap(explainer, base[i2], nsamples,
                                            seed=20000 * ci + 100 * t + r + seed * 100000) for r in range(R)])
            phibars.append(rr.mean(axis=0))
        Vtrue[ci] = np.var(np.array(phibars), axis=0, ddof=1)

    feats = []
    for j in range(d):
        tau2_true = max(float(np.var(Theta[:, j], ddof=1) - np.mean(Theta_noise[:, j])), 0.0)
        vbar_true = float(np.mean(Vtrue[:, j]))
        oracle_I2 = tau2_true / (tau2_true + vbar_true) if (tau2_true + vbar_true) > 0 else 0.0
        yj, vj = Y[:, j], Vhat[:, j]
        t2 = E.reml_tau2(yj, vj); vbar_hat = float(np.mean(vj))
        I2_hat = t2 / (t2 + vbar_hat) if (t2 + vbar_hat) > 0 else 0.0
        feats.append(dict(feature=HE.FEATURES[j], oracle_I2=float(oracle_I2),
                          tau2_true=tau2_true, vbar_true=vbar_true,
                          I2_hat=float(I2_hat), tau2_hat=float(t2),
                          naive=float(np.std(yj, ddof=1))))

    oI2 = np.array([x["oracle_I2"] for x in feats])
    I2h = np.array([x["I2_hat"] for x in feats])
    nav = np.array([x["naive"] for x in feats])

    def sr(a, b):
        return float(stats.spearmanr(a, b)[0])

    corr = dict(FedHetX_I2_vs_oracle_I2=sr(I2h, oI2), naive_vs_oracle_I2=sr(nav, oI2),
                mean_abs_I2_error=float(np.mean(np.abs(I2h - oI2))))
    return dict(seed=seed, K=K, acc=acc, features=feats, tracking=corr)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    n = int(os.environ.get("N_SEEDS", "5"))
    n_jobs = int(os.environ.get("N_JOBS", str(min(n, os.cpu_count() or 1))))
    t0 = time.time()
    print(f"=== Heart K=4 FAIR signal-fraction (oracle I2) | {n} seeds x {n_jobs} jobs ===", flush=True)
    runs = Parallel(n_jobs=n_jobs)(delayed(run)(seed=s) for s in range(n))
    keys = list(runs[0]["tracking"].keys())
    agg = {k: np.array([r["tracking"][k] for r in runs]) for k in keys}
    res = dict(
        config=dict(dataset="uci-heart-4site", K=int(runs[0]["K"]), injection="NONE",
                    target="signal fraction (oracle I2)", per_client=40, R=5, B=10,
                    oracle_per=120, oracle_R=3, T_v=10, nsamples=100, background=30,
                    seeds=list(range(n)), wall_seconds=round(time.time() - t0, 1),
                    numpy="1.26.4", shap="0.44.0"),
        multiseed={k: dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v))) for k, v in agg.items()},
        features=runs[-1]["features"], runs=runs,
    )
    out = os.path.join(here, "..", "results", "oracle_i2_heart.json")
    json.dump(res, open(out, "w"), indent=2)
    print(f"\nWrote {out}  ({time.time() - t0:.0f}s)")
    for k in agg:
        print(f"  {k:26s}: {np.nanmean(agg[k]):+.3f} +/- {np.nanstd(agg[k]):.3f}")
