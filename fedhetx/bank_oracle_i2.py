"""
Bank Marketing (K=11), NO injection: the FAIR signal-fraction test, mirroring
oracle_i2.py (Adult). Builds a high-budget reference signal fraction

    oracle_I2_j = tau2_true_j / (tau2_true_j + vbar_true_j)

by DIRECTLY measuring both components (not another REML fit):
  * tau2_true : between-site variance of near-oracle theta_k (large sample, several
    reseeds), debiased by the residual oracle-estimator variance;
  * vbar_true : the true within-site variance of the audit's reported phi_bar at the
    audit budget, measured from T_v independent phi_bar draws.

Then asks whether FedHetX I2 ranks features by oracle_I2 better than naive dispersion.
This is the Bank counterpart of results/oracle_i2_adult.json and fills the
"Bank - signal fraction" dashboard cell. Reuses bank_experiment for the data, model,
and mean|SHAP| so numbers are consistent with results/bank.json.

Output: results/oracle_i2_bank.json   (seeds run in parallel; thread-pin the workers)

Env overrides: N_SEEDS, N_JOBS, R, B, OUT. The budget actually used is what gets
written into the output config. The higher-budget re-run reported in the
supplement was produced with:

    OMP_NUM_THREADS=1 R=5 B=10 OUT=oracle_i2_bank_R5B10.json python bank_oracle_i2.py
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
import shap
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank_experiment as BK          # load_bank, mean_abs_shap, FEATURES, FEATURE_NAMES
import estimators as E


def run(seed=0, per_client=40, background=30, nsamples=100, R=3, B=6,
        oracle_per=120, oracle_R=3, T_v=10):
    rng = np.random.default_rng(seed)
    df = BK.load_bank()
    silos = [s for s, count in df["V2"].value_counts().items() if count >= 200]  # K=11
    K = len(silos); d = len(BK.FEATURES)

    Xpool = df[BK.FEATURES].values.copy(); ypool = df["y"].values
    model = HistGradientBoostingClassifier(max_depth=4, max_iter=150,
                                           learning_rate=0.1, random_state=0).fit(Xpool, ypool)
    f = lambda A: model.predict_proba(A)[:, 1]
    acc = float(model.score(Xpool, ypool))
    bg_idx = rng.choice(len(Xpool), size=min(background, len(Xpool)), replace=False)
    explainer = shap.KernelExplainer(f, Xpool[bg_idx])

    Y = np.zeros((K, d)); Vhat = np.zeros((K, d))
    Theta = np.zeros((K, d)); Theta_noise = np.zeros((K, d)); Vtrue = np.zeros((K, d))
    t0 = time.time()
    for ci, s in enumerate(silos):
        base = df[df["V2"] == s][BK.FEATURES].values          # natural, NO injection
        take = min(per_client, len(base))

        # (a) the audit's own phi_bar / v_hat at the cheap operating budget
        idx = rng.choice(len(base), size=take, replace=False)
        reseed = np.array([BK.mean_abs_shap(explainer, base[idx], nsamples,
                                            seed=1000 * ci + r + seed * 10000) for r in range(R)])
        phibar = reseed.mean(axis=0); omega_hat = reseed.var(axis=0, ddof=1)
        boots = np.array([BK.mean_abs_shap(explainer, base[rng.choice(len(base), take, replace=True)],
                                           nsamples, seed=7000 * ci + b + seed * 10000) for b in range(B)])
        total_hat = boots.var(axis=0, ddof=1)
        Vhat[ci] = np.maximum(np.maximum(0.0, total_hat - omega_hat) + omega_hat / R, 1e-12)
        Y[ci] = phibar

        # (b) near-oracle theta_k (large sample, several reseeds) + its residual noise floor
        otake = min(oracle_per, len(base))
        oidx = rng.choice(len(base), size=otake, replace=False)
        oruns = np.array([BK.mean_abs_shap(explainer, base[oidx], nsamples,
                                           seed=9000 * ci + r + seed * 10000) for r in range(oracle_R)])
        Theta[ci] = oruns.mean(axis=0)
        Theta_noise[ci] = oruns.var(axis=0, ddof=1) / oracle_R      # var of the oracle mean

        # (c) TRUE within-site variance of phi_bar at the audit budget:
        #     T_v independent draws of (fresh per_client sample + R reseeds)
        phibars = []
        for t in range(T_v):
            i2 = rng.choice(len(base), size=take, replace=False)
            rr = np.array([BK.mean_abs_shap(explainer, base[i2], nsamples,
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
        feats.append(dict(feature=BK.FEATURE_NAMES[j], oracle_I2=float(oracle_I2),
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
    return dict(seed=seed, K=K, acc=acc, features=feats,
                tracking=corr, runtime_s=time.time() - t0)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    n = int(os.environ.get("N_SEEDS", "5"))
    n_jobs = int(os.environ.get("N_JOBS", str(min(n, os.cpu_count() or 1))))
    # budget is overridable; whatever is used here is what gets recorded below
    R = int(os.environ.get("R", "3"))
    B = int(os.environ.get("B", "6"))
    out_name = os.environ.get("OUT", "oracle_i2_bank.json")
    t0 = time.time()
    print(f"=== Bank K=11 FAIR signal-fraction (oracle I2) | R={R} B={B} | "
          f"{n} seeds x {n_jobs} jobs ===", flush=True)
    runs = Parallel(n_jobs=n_jobs)(delayed(run)(seed=s, R=R, B=B) for s in range(n))
    keys = list(runs[0]["tracking"].keys())
    agg = {k: np.array([r["tracking"][k] for r in runs]) for k in keys}
    res = dict(
        config=dict(dataset="bank-marketing", client_key="V2(job)", K=int(runs[0]["K"]),
                    injection="NONE", target="signal fraction (oracle I2)",
                    per_client=40, R=R, B=B, oracle_per=120, oracle_R=3, T_v=10,
                    nsamples=100, background=30, seeds=list(range(n)),
                    wall_seconds=round(time.time() - t0, 1),
                    numpy=np.__version__, shap=shap.__version__),
        multiseed={k: dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v))) for k, v in agg.items()},
        features=runs[-1]["features"], runs=runs,
    )
    out = os.path.join(here, "..", "results", out_name)
    json.dump(res, open(out, "w"), indent=2)
    print(f"\nWrote {out}  ({time.time() - t0:.0f}s)")
    for k in agg:
        print(f"  {k:26s}: {np.nanmean(agg[k]):+.3f} +/- {np.nanstd(agg[k]):.3f}")
