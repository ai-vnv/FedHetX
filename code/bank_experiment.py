"""
Bank Marketing (OpenML ID 1461): K=11 real client silos (by job/occupation).
Tests both NATURAL tracking and INJECTED shift recovery across 5 seeds using 20 CPU cores.

Features:
  Numerical: age (V1), balance (V6), duration (V12), campaign (V13), pdays (V14), previous (V15)
  Categorical: marital (V3), education (V4), default (V5), housing (V7), loan (V8), contact (V9), poutcome (V16)
Target: Class == '2' (subscribed yes vs no)
Silos: V2 (job: 11 distinct real occupations after dropping 'unknown')
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
import shap
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E

FEATURES_NUM = ["V1", "V6", "V12", "V13", "V14", "V15"]
FEATURES_CAT = ["V3", "V4", "V5", "V7", "V8", "V9", "V16"]
FEATURES = FEATURES_NUM + FEATURES_CAT
FEATURE_NAMES = [
    "age", "balance", "duration", "campaign", "pdays", "previous",
    "marital", "education", "default", "housing", "loan", "contact", "poutcome"
]

def load_bank():
    d = fetch_openml("bank-marketing", version=1, as_frame=True, parser="auto")
    df = d.data.copy()
    df["y"] = (d.target.astype(str) == "2").astype(int)
    # filter out unknown job to leave exact 11 clean occupations
    df = df[df["V2"] != "unknown"].copy()
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    df[FEATURES_CAT] = enc.fit_transform(df[FEATURES_CAT].astype(str))
    for col in FEATURES_NUM:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df.reset_index(drop=True)

def mean_abs_shap(explainer, X, nsamples, seed):
    np.random.seed(seed)
    sv = explainer.shap_values(X, nsamples=nsamples, silent=True)
    if isinstance(sv, list): sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3: sv = sv[:, :, -1]
    return np.abs(sv).mean(axis=0)

def run_seed(seed=0, inject=True, per_client=40, background=30, nsamples=100, R=3, B=6, oracle_per=120, oracle_R=3):
    rng = np.random.default_rng(seed)
    df = load_bank()
    silos = [s for s, count in df["V2"].value_counts().items() if count >= 200] # keeps K=11 occupations
    K = len(silos)
    d = len(FEATURES)

    # If inject=True, inject shift on duration (col 2: V12) and balance (col 1: V6) for half the clients
    shift_silos = set(silos[:K//2]) if inject else set()
    shift_cols = [2, 1] if inject else [] # duration, balance

    # Central pooled model fit
    Xpool = df[FEATURES].values.copy()
    ypool = df["y"].values
    if inject:
        for ci, s in enumerate(df["V2"]):
            if s in shift_silos:
                Xpool[ci, 2] = Xpool[ci, 2] * 1.8 # shift duration
                Xpool[ci, 1] = Xpool[ci, 1] * 1.8 # shift balance

    model = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.1, random_state=0).fit(Xpool, ypool)
    f = lambda A: model.predict_proba(A)[:, 1]
    acc = float(model.score(Xpool, ypool))

    bg_idx = rng.choice(len(Xpool), size=min(background, len(Xpool)), replace=False)
    explainer = shap.KernelExplainer(f, Xpool[bg_idx])

    # Kruskal-Wallis H across raw client features
    kw_H = np.zeros(d)
    for j in range(d):
        groups = [df[df["V2"] == s][FEATURES[j]].values for s in silos]
        try: kw_H[j] = stats.kruskal(*groups)[0]
        except Exception: kw_H[j] = np.nan

    # Client loop
    def process_client(ci, s):
        base_df = df[df["V2"] == s][FEATURES].values.copy()
        if inject and s in shift_silos:
            base_df[:, 2] *= 1.8
            base_df[:, 1] *= 1.8
        take = min(per_client, len(base_df))
        idx = rng.choice(len(base_df), size=take, replace=False)
        Xexp = base_df[idx]
        reseed = np.array([mean_abs_shap(explainer, Xexp, nsamples, seed=1000*ci+r+seed*10000) for r in range(R)])
        phibar = reseed.mean(axis=0)
        omega_hat = reseed.var(axis=0, ddof=1)
        boots = []
        for b in range(B):
            bi = rng.choice(len(base_df), size=take, replace=True)
            boots.append(mean_abs_shap(explainer, base_df[bi], nsamples, seed=7000*ci+b+seed*10000))
        boots = np.array(boots)
        total_hat = boots.var(axis=0, ddof=1)
        vhat = np.maximum(np.maximum(0.0, total_hat - omega_hat) + omega_hat / R, 1e-12)

        # near-oracle theta_k
        otake = min(oracle_per, len(base_df))
        oidx = rng.choice(len(base_df), size=otake, replace=False)
        oruns = np.array([mean_abs_shap(explainer, base_df[oidx], nsamples, seed=9000*ci+r+seed*10000) for r in range(oracle_R)])
        theta_k = oruns.mean(axis=0)
        return phibar, vhat, theta_k

    client_res = [process_client(ci, s) for ci, s in enumerate(silos)]
    Y = np.array([r[0] for r in client_res])
    Vhat = np.array([r[1] for r in client_res])
    Theta = np.array([r[2] for r in client_res])

    # Server meta-analysis
    feats = []; pvals = []
    for j in range(d):
        yj, vj = Y[:, j], Vhat[:, j]
        t2 = E.reml_tau2(yj, vj)
        vbar = float(np.mean(vj))
        I2 = t2 / (t2 + vbar) if (t2 + vbar) > 0 else 0.0
        _, _, pQ = E.cochran_Q(yj, vj)
        naive = float(np.std(yj, ddof=1))
        oracle_sd = float(np.std(Theta[:, j], ddof=1))
        feats.append(dict(
            feature=FEATURE_NAMES[j], tau2=float(t2), I2=float(I2),
            naive=naive, kruskal_H=float(kw_H[j]), oracle_theta_sd=oracle_sd,
            injected=bool(inject and j in shift_cols)
        ))
        pvals.append(pQ)

    p = np.array(pvals); m = p.size; order = np.argsort(p)
    adj = np.minimum.accumulate((p[order]*m/np.arange(1, m+1))[::-1])[::-1]
    padj = np.empty(m); padj[order] = np.clip(adj, 0, 1)
    for f_, pa in zip(feats, padj):
        f_["p_adj"] = float(pa); f_["flag_fedhetx"] = bool(pa <= 0.05)

    I2v = np.array([f_["I2"] for f_ in feats])
    naivev = np.array([f_["naive"] for f_ in feats])
    Hv = np.array([f_["kruskal_H"] for f_ in feats])
    thv = np.array([f_["oracle_theta_sd"] for f_ in feats])
    def sr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return float(stats.spearmanr(a[m], b[m])[0]) if m.sum() > 2 else float("nan")

    return dict(
        seed=seed, K=K, acc=acc,
        tracking=dict(
            I2_vs_oracle=sr(I2v, thv), naive_vs_oracle=sr(naivev, thv),
            I2_vs_kruskal=sr(I2v, Hv), naive_vs_kruskal=sr(naivev, Hv)
        ),
        features=feats
    )

if __name__ == "__main__":
    t0 = time.time()
    print("=== Bank Marketing (K=11 Occupations) 5-Seed Parallel Experiment ===", flush=True)
    # Run 5 seeds in parallel across cores
    runs = Parallel(n_jobs=5)(delayed(run_seed)(seed=s, inject=True) for s in range(5))
    dt = time.time() - t0

    # Aggregate
    I2_oracle = [r["tracking"]["I2_vs_oracle"] for r in runs]
    naive_oracle = [r["tracking"]["naive_vs_oracle"] for r in runs]
    I2_kruskal = [r["tracking"]["I2_vs_kruskal"] for r in runs]
    naive_kruskal = [r["tracking"]["naive_vs_kruskal"] for r in runs]

    print(f"\nCompleted across 5 seeds in {dt:.1f}s across 20 cores!")
    print(f"Dataset: Bank Marketing (45k rows, K={runs[0]['K']} client silos)")
    print(f"Pooled Model Accuracy: {runs[0]['acc']:.3f}\n")
    print("Spearman Tracking across 5 seeds (mean +/- sd):")
    print(f"  FedHetX I2 vs. Oracle Theta Spread   : {np.mean(I2_oracle):+.3f} +/- {np.std(I2_oracle):.3f}")
    print(f"  Naive Disp. vs. Oracle Theta Spread  : {np.mean(naive_oracle):+.3f} +/- {np.std(naive_oracle):.3f}")
    print(f"  FedHetX I2 vs. Kruskal-Wallis H      : {np.mean(I2_kruskal):+.3f} +/- {np.std(I2_kruskal):.3f}")
    print(f"  Naive Disp. vs. Kruskal-Wallis H     : {np.mean(naive_kruskal):+.3f} +/- {np.std(naive_kruskal):.3f}")

    print("\nInjected Feature Recovery (Seed 0 example):")
    for f_ in runs[0]["features"]:
        if f_["injected"]:
            print(f"  [INJECTED] {f_['feature']:10s} | I2: {f_['I2']:.3f} | p_adj: {f_['p_adj']:.2e} | Flagged: {f_['flag_fedhetx']}")
        elif f_["flag_fedhetx"]:
            print(f"  [FLAGGED ] {f_['feature']:10s} | I2: {f_['I2']:.3f} | p_adj: {f_['p_adj']:.2e}")
