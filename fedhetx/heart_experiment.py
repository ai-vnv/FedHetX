"""
NATURAL cross-silo heterogeneity: UCI Heart Disease, 4 real hospital sites.

Unlike the Adult / MNIST audits (which INJECT a controlled shift to manufacture
ground truth), this experiment uses genuinely different hospitals as clients and
NO injection at all -- the heterogeneity, if any, is real. Sites:
  Cleveland (n=303), Hungarian (294), Switzerland (123), VA Long Beach (200).
K=4 is small (below the paper's comfort zone) -- honestly underpowered, reported
as such, exactly like the credit-g (K=6) result.

Design:
  * one shared global model f (HistGradientBoosting on pooled data; the paper
    studies explanation OF a fixed f);
  * each site explains f with KernelSHAP -> mean|SHAP| per feature;
  * FedHetX (R reseeds + B bootstraps) -> per-feature I2 with Q-profile CI, flags;
  * naive cross-site dispersion for contrast.

Ground truth WITHOUT injection (two independent checks the server never uses):
  (1) raw cross-site divergence per feature: Kruskal-Wallis H on the raw feature
      values across the 4 sites -- a feature whose distribution genuinely differs
      across hospitals should have large H;
  (2) near-oracle explanation heterogeneity: theta_k per site at a large SHAP
      budget (low explainer noise) -> between-site SD of theta_k.
We then ask whether FedHetX I2 tracks (1)/(2) better than naive dispersion does.

Output: results/heart_natural.json
"""
from __future__ import annotations
import os, sys, io, json, time, urllib.request
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
import shap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E

BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
SITES = ["cleveland", "hungarian", "switzerland", "va"]
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
# well-populated across all four sites (slope/ca/thal are mostly missing off-Cleveland).
# chol is EXCLUDED: it is the missing code (0) at Switzerland/VA, so imputing it
# manufactures an attribution difference that is an artifact, not clinical heterogeneity.
FEATURES = ["age", "sex", "cp", "trestbps", "fbs", "restecg",
            "thalach", "exang", "oldpeak"]


def load_sites():
    frames = {}
    for s in SITES:
        raw = urllib.request.urlopen(BASE + f"processed.{s}.data", timeout=30).read().decode()
        df = pd.read_csv(io.StringIO(raw), header=None, names=COLS, na_values="?")
        # chol==0 is the missing code at Switzerland/VA -> treat as NaN
        df.loc[df["chol"] == 0, "chol"] = np.nan
        df["y"] = (df["num"] > 0).astype(int)
        frames[s] = df
    return frames


def mean_abs_shap(explainer, X, nsamples, seed):
    np.random.seed(seed)
    sv = explainer.shap_values(X, nsamples=nsamples, silent=True)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    return np.abs(sv).mean(axis=0)


def run(per_client=40, background=30, nsamples=100, R=5, B=10,
        oracle_per=120, oracle_R=3, seed=0):
    rng = np.random.default_rng(seed)
    frames = load_sites()
    d = len(FEATURES)

    # global median imputation (site-agnostic, so it does not encode site)
    pooled = pd.concat([frames[s][FEATURES] for s in SITES], ignore_index=True)
    medians = pooled.median()
    Xs, ys = {}, {}
    for s in SITES:
        X = frames[s][FEATURES].fillna(medians).astype(float).values
        Xs[s] = X; ys[s] = frames[s]["y"].values
    Xpool = np.vstack([Xs[s] for s in SITES])
    ypool = np.concatenate([ys[s] for s in SITES])

    # shared fixed model f (central fit on pooled data)
    hp = dict(max_depth=3, max_iter=200, learning_rate=0.08, random_state=0)
    model = HistGradientBoostingClassifier(**hp).fit(Xpool, ypool)
    f = lambda A: model.predict_proba(A)[:, 1]
    acc = float(model.score(Xpool, ypool))

    bg_idx = rng.choice(len(Xpool), size=min(background, len(Xpool)), replace=False)
    explainer = shap.KernelExplainer(f, Xpool[bg_idx])

    # (1) raw cross-site divergence per feature (Kruskal-Wallis across sites)
    kw_H = np.zeros(d)
    for j in range(d):
        groups = [frames[s][FEATURES[j]].dropna().values for s in SITES]
        groups = [g for g in groups if len(g) > 1]
        try:
            kw_H[j] = stats.kruskal(*groups)[0]
        except Exception:
            kw_H[j] = np.nan

    Y = np.zeros((len(SITES), d)); Vhat = np.zeros((len(SITES), d))
    Theta = np.zeros((len(SITES), d))       # near-oracle theta_k
    t0 = time.time()
    for ci, s in enumerate(SITES):
        base = Xs[s]
        take = min(per_client, len(base))
        idx = rng.choice(len(base), size=take, replace=False)
        Xexp = base[idx]
        reseed = np.array([mean_abs_shap(explainer, Xexp, nsamples, seed=1000*ci+r)
                           for r in range(R)])
        phibar = reseed.mean(axis=0)
        omega_hat = reseed.var(axis=0, ddof=1)
        boots = []
        for b in range(B):
            bi = rng.choice(len(base), size=take, replace=True)
            boots.append(mean_abs_shap(explainer, base[bi], nsamples, seed=7000*ci+b))
        boots = np.array(boots)
        total_hat = boots.var(axis=0, ddof=1)
        vhat = np.maximum(np.maximum(0.0, total_hat - omega_hat) + omega_hat / R, 1e-12)
        Y[ci] = phibar; Vhat[ci] = vhat
        # near-oracle theta_k: large sample + reseeds -> low noise
        otake = min(oracle_per, len(base))
        oidx = rng.choice(len(base), size=otake, replace=False)
        oruns = np.array([mean_abs_shap(explainer, base[oidx], nsamples, seed=9000*ci+r)
                          for r in range(oracle_R)])
        Theta[ci] = oruns.mean(axis=0)
        print(f"  {s:12s} n={len(base)} explained={take} ({time.time()-t0:.0f}s)", flush=True)

    # server-side per-feature meta-analysis
    feats = []; pvals = []
    for j in range(d):
        yj, vj = Y[:, j], Vhat[:, j]
        t2 = E.reml_tau2(yj, vj)
        vbar = float(np.mean(vj))
        I2 = t2 / (t2 + vbar) if (t2 + vbar) > 0 else 0.0
        lo, hi = E.qprofile_tau2_ci(yj, vj)
        _, _, pQ = E.cochran_Q(yj, vj)
        naive = float(np.std(yj, ddof=1))
        oracle_sd = float(np.std(Theta[:, j], ddof=1))     # between-site theta spread
        feats.append(dict(feature=FEATURES[j], tau2=float(t2), I2=float(I2),
                          I2lo=float(lo/(lo+vbar) if lo+vbar>0 else 0),
                          I2hi=float(hi/(hi+vbar) if hi+vbar>0 else 0),
                          naive=naive, kruskal_H=float(kw_H[j]),
                          oracle_theta_sd=oracle_sd,
                          mean_attr=float(np.mean(Y[:, j]))))
        pvals.append(pQ)
    p = np.array(pvals); m = p.size; order = np.argsort(p)
    adj = np.minimum.accumulate((p[order]*m/np.arange(1, m+1))[::-1])[::-1]
    padj = np.empty(m); padj[order] = np.clip(adj, 0, 1)
    mx = max(f_["naive"] for f_ in feats) or 1.0
    for f_, pa in zip(feats, padj):
        f_["p_adj"] = float(pa); f_["flag_fedhetx"] = bool(pa <= 0.05)
        f_["naive_norm"] = f_["naive"]/mx

    # how well does each estimator track the two independent truth signals?
    I2v = np.array([f_["I2"] for f_ in feats])
    naivev = np.array([f_["naive"] for f_ in feats])
    Hv = np.array([f_["kruskal_H"] for f_ in feats])
    thv = np.array([f_["oracle_theta_sd"] for f_ in feats])
    def sr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return float(stats.spearmanr(a[m], b[m])[0]) if m.sum() > 2 else float("nan")
    corr = dict(
        I2_vs_kruskal=sr(I2v, Hv), naive_vs_kruskal=sr(naivev, Hv),
        I2_vs_oracle=sr(I2v, thv), naive_vs_oracle=sr(naivev, thv))

    out = dict(config=dict(dataset="uci-heart-4site", K=len(SITES), sites=SITES,
                           features=FEATURES, injection="NONE (natural heterogeneity)",
                           per_client=per_client, R=R, B=B, model="HistGradientBoosting",
                           acc_pooled=acc,
                           site_disease_rate={s: float(ys[s].mean()) for s in SITES}),
               features=feats, tracking_spearman=corr, runtime_s=time.time()-t0)
    return out


def multi(n_seeds=5):
    runs = [run(seed=s) for s in range(n_seeds)]
    keys = list(runs[0]["tracking_spearman"].keys())
    agg = {k: np.array([r["tracking_spearman"][k] for r in runs]) for k in keys}
    flag_freq = {}
    for f_ in runs[0]["features"]:
        name = f_["feature"]
        flags = [any(g["feature"] == name and g["flag_fedhetx"] for g in r["features"])
                 for r in runs]
        flag_freq[name] = f"{sum(flags)}/{n_seeds}"
    return runs, agg, flag_freq


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    runs, agg, flag_freq = multi(5)
    res = runs[0]
    res["multiseed"] = dict(
        n_seeds=5,
        tracking_spearman_mean={k: float(np.nanmean(v)) for k, v in agg.items()},
        tracking_spearman_sd={k: float(np.nanstd(v)) for k, v in agg.items()},
        flag_freq=flag_freq)
    json.dump(res, open(os.path.join(here, "..", "results", "heart_natural.json"), "w"), indent=2)
    print("\n=== UCI Heart, 4 real hospitals, NO injection (K=4), chol excluded ===")
    print(f"pooled acc {res['config']['acc_pooled']:.3f}; "
          f"disease rates {res['config']['site_disease_rate']}")
    print("\nSpearman tracking of independent truth signals (mean +/- sd over 5 seeds):")
    for k in agg:
        print(f"  {k:22s}: {np.nanmean(agg[k]):+.3f} +/- {np.nanstd(agg[k]):.3f}")
    print("\nFedHetX flag frequency over 5 seeds:")
    for name, fr in flag_freq.items():
        print(f"  {name:10s} {fr}")
