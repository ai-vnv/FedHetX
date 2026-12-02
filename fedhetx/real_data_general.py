"""
General real-data runner: supports two datasets and two explainers, so the paper
rests on more than one benchmark and more than one attribution method
(explainer-agnostic robustness).

Datasets : adult (split by occupation), credit-g (split by purpose)
Explainers: kernelshap (shap.KernelExplainer), permutation (model-agnostic,
            stochastic marginal-permutation importance)

Everything else follows the FedHetX protocol exactly as in real_data_experiment.py.
Ground truth via injected covariate shift on two features for half the clients.
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
import shap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E
from calibration import calibrated_flags

DATASETS = {
    "adult": dict(
        openml=("adult", 2),
        features=["age", "education-num", "hours-per-week", "capital-gain",
                  "capital-loss", "workclass", "marital-status", "sex"],
        cat=["workclass", "marital-status", "sex"],
        client_key="occupation", drop_key_val="?",
        target_pos=">50K", shift=["hours-per-week", "education-num"], min_client=800),
    "credit-g": dict(
        openml=("credit-g", 1),
        features=["duration", "credit_amount", "age", "installment_commitment",
                  "employment", "housing", "savings_status", "checking_status"],
        cat=["employment", "housing", "savings_status", "checking_status"],
        client_key="purpose", drop_key_val=None,
        target_pos="bad", shift=["duration", "credit_amount"], min_client=40),
}


def load(name):
    cfg = DATASETS[name]
    d = fetch_openml(cfg["openml"][0], version=cfg["openml"][1],
                     as_frame=True, parser="auto")
    X = d.data[cfg["features"]].copy()
    key = d.data[cfg["client_key"]].astype(str)
    y = d.target.astype(str).str.contains(cfg["target_pos"]).astype(int).values
    mask = (~X.isna().any(axis=1)).values
    if cfg["drop_key_val"] is not None:
        mask &= (key != cfg["drop_key_val"]).values
    X, y, key = X[mask], y[mask], key[mask]
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X[cfg["cat"]] = enc.fit_transform(X[cfg["cat"]].astype(str))
    return X.astype(float).reset_index(drop=True), y, key.reset_index(drop=True), cfg


def make_explainer(kind, model, background):
    f = lambda A: model.predict_proba(A)[:, 1]
    if kind == "kernelshap":
        ex = shap.KernelExplainer(f, background)

        def explain(Xexp, m, seed):
            np.random.seed(seed)
            sv = ex.shap_values(Xexp, nsamples=m, silent=True)
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[:, :, -1]
            return np.abs(sv).mean(axis=0)
        return explain
    elif kind == "permutation":
        def explain(Xexp, m, seed):
            rng = np.random.default_rng(seed)
            base = f(Xexp)
            d = Xexp.shape[1]
            imp = np.zeros(d)
            for j in range(d):
                acc = 0.0
                for _ in range(m):
                    Xp = Xexp.copy()
                    idx = rng.integers(0, len(background), size=len(Xexp))
                    Xp[:, j] = background[idx, j]
                    acc += np.abs(f(Xp) - base).mean()
                imp[j] = acc / m
            return imp
        return explain
    raise ValueError(kind)


def run(dataset="credit-g", explainer="kernelshap", K_max=8, per_client=25,
        background=30, m=100, R=3, B=6, shift_scale=1.8, shift_fraction=0.5,
        seed=0):
    rng = np.random.default_rng(seed)
    X, y, key, cfg = load(dataset)
    feats = cfg["features"]; d = len(feats)
    model = HistGradientBoostingClassifier(max_depth=4, max_iter=150,
                                            learning_rate=0.1, random_state=0)
    model.fit(X.values, y)
    acc = float(model.score(X.values, y))

    bg_idx = rng.choice(len(X), size=min(background, len(X)), replace=False)
    bg = X.values[bg_idx]
    if explainer == "permutation":
        m = min(m, 60)
    explain = make_explainer(explainer, model, bg)

    counts = key.value_counts()
    clients = [c for c in counts.index if counts[c] >= cfg["min_client"]][:K_max]
    shift_clients = set(rng.choice(clients, size=max(1, int(len(clients) * shift_fraction)),
                                   replace=False))
    shift_cols = [feats.index(fn) for fn in cfg["shift"]]

    Y = np.zeros((len(clients), d)); Vhat = np.zeros((len(clients), d))
    Sig = np.zeros((len(clients), d)); Om = np.zeros((len(clients), d))
    t0 = time.time()
    for ci, c in enumerate(clients):
        idx = np.where(key.values == c)[0]
        base = X.values[idx]

        def maybe_shift(A):
            A = A.copy()
            if c in shift_clients:
                for col in shift_cols:
                    A[:, col] = A[:, col] * shift_scale
            return A

        take = min(per_client, len(base))
        exp_idx = rng.choice(len(base), size=take, replace=False)
        Xexp = maybe_shift(base[exp_idx])
        reseed = np.array([explain(Xexp, m, 1000 * ci + r) for r in range(R)])
        phibar = reseed.mean(axis=0)
        omega_hat = reseed.var(axis=0, ddof=1) if R > 1 else np.zeros(d)
        boots = []
        for b in range(B):
            bi = rng.choice(len(base), size=take, replace=True)
            boots.append(explain(maybe_shift(base[bi]), m, 7000 * ci + b))
        total_hat = np.array(boots).var(axis=0, ddof=1) if B > 1 else np.zeros(d)
        samp_hat = np.maximum(0.0, total_hat - omega_hat)
        vhat = np.maximum(samp_hat + omega_hat / max(R, 1), 1e-10)
        Y[ci] = phibar; Vhat[ci] = vhat
        Sig[ci] = samp_hat; Om[ci] = omega_hat
        print(f"  [{dataset}/{explainer}] client {ci+1}/{len(clients)} '{c}' "
              f"n={len(base)} shift={c in shift_clients} ({time.time()-t0:.1f}s)", flush=True)

    feats_out, pvals = [], []
    for j in range(d):
        yj, vj = Y[:, j], Vhat[:, j]
        t2 = E.reml_tau2(yj, vj); vbar = float(np.mean(vj))
        I2 = t2 / (t2 + vbar) if (t2 + vbar) > 0 else 0.0
        lo, hi = E.qprofile_tau2_ci(yj, vj)
        I2lo = lo / (lo + vbar) if (lo + vbar) > 0 else 0.0
        I2hi = hi / (hi + vbar) if (hi + vbar) > 0 else 0.0
        _, _, pQ = E.cochran_Q(yj, vj)
        feats_out.append(dict(feature=feats[j], tau2=t2, I2=I2, I2lo=I2lo,
                              I2hi=I2hi, pQ=pQ, naive=float(np.std(yj, ddof=1)),
                              injected=bool(feats[j] in cfg["shift"])))
        pvals.append(pQ)
    p = np.array(pvals); mm = p.size; order = np.argsort(p)
    adj_sorted = np.minimum.accumulate((p[order] * mm / np.arange(1, mm + 1))[::-1])[::-1]
    padj = np.empty(mm); padj[order] = np.clip(adj_sorted, 0, 1)
    mx = max(f["naive"] for f in feats_out) or 1.0
    for f_, pa in zip(feats_out, padj):
        f_["p_adj"] = float(pa); f_["flag"] = bool(pa <= 0.05)
        f_["naive_norm"] = f_["naive"] / mx
    cal = calibrated_flags(Y, Sig, Om, R, B, alpha=0.05, seed=0)
    for j, f_ in enumerate(feats_out):
        f_["p_cal"] = float(cal["p_cal"][j])
        f_["p_adj_cal"] = float(cal["p_adj_cal"][j])
        f_["flag_cal"] = bool(cal["flag_cal"][j])
    return dict(config=dict(dataset=dataset, explainer=explainer, K=len(clients),
                            clients=list(clients), shift=cfg["shift"],
                            shift_clients=sorted(shift_clients), acc=acc,
                            m=m, R=R, B=B), features=feats_out,
                runtime_s=time.time()-t0,
                Y=Y.tolist(), Vhat=Vhat.tolist(),
                Sigma=Sig.tolist(), Omega=Om.tolist())


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    resdir = os.path.join(here, "..", "results")
    jobs = [("credit-g", "kernelshap"), ("adult", "permutation")]
    for ds, ex in jobs:
        print(f"\n=== {ds} / {ex} ===")
        r = run(dataset=ds, explainer=ex)
        json.dump(r, open(os.path.join(resdir, f"real_{ds}_{ex}.json"), "w"), indent=2)
        print(f"  acc={r['config']['acc']:.3f} runtime={r['runtime_s']:.1f}s")
        for f in r["features"]:
            tag = "INJ" if f["injected"] else "   "
            print(f"    {f['feature']:20s} {tag} I2={f['I2']:.3f} "
                  f"naive={f['naive_norm']:.2f} p_adj={f['p_adj']:.4f} "
                  f"flag={f['flag']} | p_adj_cal={f['p_adj_cal']:.4f} "
                  f"flag_cal={f['flag_cal']}")
