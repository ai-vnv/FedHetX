"""
Adult-by-occupation (K=10), NO injection: does FedHetX I2 track INPUT-SPACE client
heterogeneity (Kruskal-Wallis H across silos) better than naive dispersion?

This fills the "Adult - input heterogeneity" cell that heart_natural / bank already
report (I2_vs_kruskal, naive_vs_kruskal). Kruskal-Wallis H is computed on the raw
input feature values across the 10 occupation groups (deterministic, no explainer).
For each seed we run the cheap FedHetX audit (R reseeds + B bootstraps) to get I2 and
naive per feature, then Spearman-correlate each against the H vector; we average over
seeds. No oracle-theta budget is needed here (that only feeds the magnitude target).

Output: results/adult_kruskal.json      (seeds run in parallel; thread-pin the workers)
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
import shap
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_data_experiment as RD
import estimators as E


def run(seed=0, K_max=10, per_client=25, background=30, nsamples=100, R=5, B=10):
    rng = np.random.default_rng(seed)
    X, y, occ = RD.load_adult()
    d = len(RD.FEATURES)
    hp = dict(max_depth=4, max_iter=150, learning_rate=0.1, random_state=0)
    model = HistGradientBoostingClassifier(**hp).fit(X.values, y)
    f = lambda A: model.predict_proba(A)[:, 1]
    bg = rng.choice(len(X), size=background, replace=False)
    explainer = shap.KernelExplainer(f, X.values[bg])
    clients = list(occ.value_counts().index[:K_max])

    # Kruskal-Wallis H per feature across the raw input distributions of the silos
    # (deterministic; identical every seed, but recomputed here for a self-contained run)
    kw_H = np.full(d, np.nan)
    for j in range(d):
        groups = [X.values[occ.values == c, j] for c in clients]
        try:
            kw_H[j] = stats.kruskal(*groups)[0]
        except Exception:
            kw_H[j] = np.nan

    Y = np.zeros((len(clients), d)); Vhat = np.zeros((len(clients), d))
    t0 = time.time()
    for ci, c in enumerate(clients):
        base = X.values[occ.values == c]
        take = min(per_client, len(base))
        idx = rng.choice(len(base), size=take, replace=False)
        Xexp = base[idx]                       # NO shift -- natural only
        reseed = np.array([RD.mean_abs_shap(explainer, Xexp, nsamples, seed=1000 * ci + r)
                           for r in range(R)])
        phibar = reseed.mean(axis=0); omega_hat = reseed.var(axis=0, ddof=1)
        boots = np.array([RD.mean_abs_shap(explainer, base[rng.choice(len(base), take, replace=True)],
                                           nsamples, seed=7000 * ci + b) for b in range(B)])
        total_hat = boots.var(axis=0, ddof=1)
        Vhat[ci] = np.maximum(np.maximum(0.0, total_hat - omega_hat) + omega_hat / R, 1e-12)
        Y[ci] = phibar

    feats = []
    for j in range(d):
        yj, vj = Y[:, j], Vhat[:, j]
        t2 = E.reml_tau2(yj, vj); vbar = float(np.mean(vj))
        I2 = t2 / (t2 + vbar) if t2 + vbar > 0 else 0.0
        feats.append(dict(feature=RD.FEATURES[j], I2=float(I2),
                          naive=float(np.std(yj, ddof=1)), kruskal_H=float(kw_H[j])))
    I2v = np.array([f_["I2"] for f_ in feats])
    nav = np.array([f_["naive"] for f_ in feats])
    Hv = np.array([f_["kruskal_H"] for f_ in feats])

    def sr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return float(stats.spearmanr(a[m], b[m])[0]) if m.sum() > 2 else float("nan")

    corr = dict(I2_vs_kruskal=sr(I2v, Hv), naive_vs_kruskal=sr(nav, Hv))
    return dict(seed=seed, K=len(clients), features=feats,
                tracking_spearman=corr, runtime_s=time.time() - t0)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    n = int(os.environ.get("N_SEEDS", "5"))
    n_jobs = int(os.environ.get("N_JOBS", str(min(n, os.cpu_count() or 1))))
    t0 = time.time()
    print(f"=== Adult K=10 input-heterogeneity (Kruskal-Wallis) | {n} seeds x {n_jobs} jobs ===", flush=True)
    runs = Parallel(n_jobs=n_jobs)(delayed(run)(seed=s) for s in range(n))
    keys = list(runs[0]["tracking_spearman"].keys())
    agg = {k: np.array([r["tracking_spearman"][k] for r in runs]) for k in keys}
    res = dict(
        config=dict(dataset="adult-occupation-natural", K=int(runs[0]["K"]),
                    injection="NONE", target="input-space (Kruskal-Wallis H)",
                    R=5, B=10, per_client=25, seeds=list(range(n)),
                    wall_seconds=round(time.time() - t0, 1)),
        multiseed=dict(n_seeds=n,
                       mean={k: float(np.nanmean(v)) for k, v in agg.items()},
                       sd={k: float(np.nanstd(v)) for k, v in agg.items()}),
        runs=runs,
    )
    out = os.path.join(here, "..", "results", "adult_kruskal.json")
    json.dump(res, open(out, "w"), indent=2)
    print(f"\nWrote {out}  ({time.time() - t0:.0f}s)")
    for k in agg:
        print(f"  {k:20s}: {np.nanmean(agg[k]):+.3f} +/- {np.nanstd(agg[k]):.3f}")
