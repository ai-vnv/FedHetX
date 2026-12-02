"""
REAL-DATA experiment for the FedHetX paper (paper Q3).

Dataset : UCI/OpenML Adult Census Income (48,842 rows) -- a real, standard
          benchmark. Clients = natural split by `occupation` (non-IID + size
          imbalance, exactly the cross-silo regime).
Model f : one shared HistGradientBoosting classifier (the fixed global model;
          the paper studies explanation, not training).
Explainer: KernelSHAP -- model-agnostic and STOCHASTIC (its Monte-Carlo coalition
          sampling is the explainer-noise source xi the paper models).
Protocol: FedHetX -- per client, R reseeded SHAP runs (explainer noise) + B
          bootstrap SHAP runs (data+explainer noise); server runs per-feature
          REML meta-analysis with Q-profile CIs and Benjamini-Hochberg.

Ground truth for validation: we inject a controlled covariate SHIFT into a chosen
feature for a subset of clients, creating a genuinely heterogeneous ("signal")
feature on real data. This is the paper's specified semi-synthetic-on-real design
and is labelled as such -- not presented as naturally-occurring ground truth.
"""
from __future__ import annotations
import os, sys, time, json, argparse
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
import shap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E
from calibration import calibrated_flags

FEATURES = ["age", "education-num", "hours-per-week", "capital-gain",
            "capital-loss", "workclass", "marital-status", "sex"]
CAT = ["workclass", "marital-status", "sex"]
SHIFT_FEATURES = ["hours-per-week", "education-num"]  # inject signal here


def load_adult():
    d = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    X = d.data[FEATURES].copy()
    y = (d.target.astype(str).str.contains(">50K")).astype(int).values
    # drop rows with missing occupation (the client key) or features
    occ = d.data["occupation"].astype(str)
    mask = (occ != "?") & (~X.isna().any(axis=1))
    X, y, occ = X[mask], y[mask.values], occ[mask]
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X[CAT] = enc.fit_transform(X[CAT].astype(str))
    return X.astype(float).reset_index(drop=True), y[mask.values[mask.values]] if False else y, occ.reset_index(drop=True)


def mean_abs_shap(explainer, Xexp, nsamples, seed):
    np.random.seed(seed)
    sv = explainer.shap_values(Xexp, nsamples=nsamples, silent=True)
    if isinstance(sv, list):        # binary -> take positive class
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                # (n, d, classes)
        sv = sv[:, :, -1]
    return np.abs(sv).mean(axis=0)   # (d,) mean|shap| per feature


def run(K_max=10, per_client=25, background=30, nsamples=100, R=3, B=6,
        shift_scale=1.8, shift_fraction=0.5, seed=0, probe=False,
        boot_from="silo"):
    # boot_from: "silo" redraws each bootstrap set from the whole silo (released
    # results); "Dk" resamples the explained set D_k itself.
    rng = np.random.default_rng(seed)
    X, y, occ = load_adult()
    d = len(FEATURES)

    # global fixed model. The paper studies explanations OF a given f, so f is
    # fit on all data; accuracy is reported only as context. Report both an
    # in-sample figure and an honest held-out estimate from an identically
    # configured model, so neither is mistaken for the other.
    hp = dict(max_depth=4, max_iter=150, learning_rate=0.1, random_state=0)
    model = HistGradientBoostingClassifier(**hp)
    model.fit(X.values, y)
    f = lambda A: model.predict_proba(A)[:, 1]

    Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2,
                                          random_state=0, stratify=y)
    acc_heldout = float(HistGradientBoostingClassifier(**hp)
                        .fit(Xtr, ytr).score(Xte, yte))

    # background summary for KernelSHAP
    bg_idx = rng.choice(len(X), size=background, replace=False)
    background_data = X.values[bg_idx]
    explainer = shap.KernelExplainer(f, background_data)

    # choose clients = largest occupations
    counts = occ.value_counts()
    clients = list(counts.index[:K_max])
    # half the clients get the injected covariate shift
    shift_clients = set(rng.choice(clients, size=int(len(clients) * shift_fraction),
                                   replace=False))
    shift_cols = [FEATURES.index(fn) for fn in SHIFT_FEATURES]

    if probe:
        clients = clients[:1]; R = 1; B = 1

    Y = np.zeros((len(clients), d)); Vhat = np.zeros((len(clients), d))
    # the two variance components are reported separately: the calibrated null
    # needs the split, not only the sum (see calibration.py). Payload 3d+1.
    Sig = np.zeros((len(clients), d)); Om = np.zeros((len(clients), d))
    t0 = time.time()
    for ci, c in enumerate(clients):
        idx = np.where(occ.values == c)[0]
        base = X.values[idx]
        # apply controlled shift for shift_clients (scales the signal features)
        def maybe_shift(A):
            A = A.copy()
            if c in shift_clients:
                for col in shift_cols:
                    A[:, col] = A[:, col] * shift_scale
            return A

        # sample the instances this client explains
        take = min(per_client, len(base))
        exp_idx = rng.choice(len(base), size=take, replace=False)
        Xexp = maybe_shift(base[exp_idx])

        # R reseeded runs (same data, different seed) -> explainer noise
        reseed = np.array([mean_abs_shap(explainer, Xexp, nsamples,
                                         seed=1000 * ci + r) for r in range(R)])
        phibar = reseed.mean(axis=0)
        omega_hat = reseed.var(axis=0, ddof=1) if R > 1 else np.zeros(d)

        # B bootstrap runs (resample instances) -> data+explainer noise
        boots = []
        for b in range(B):
            pool = base if boot_from == "silo" else base[exp_idx]
            bi = rng.choice(len(pool), size=take, replace=True)
            Xb = maybe_shift(pool[bi])
            boots.append(mean_abs_shap(explainer, Xb, nsamples,
                                       seed=7000 * ci + b))
        boots = np.array(boots)
        total_hat = boots.var(axis=0, ddof=1) if B > 1 else np.zeros(d)

        samp_hat = np.maximum(0.0, total_hat - omega_hat)
        vhat = np.maximum(samp_hat + omega_hat / max(R, 1), 1e-10)
        Y[ci] = phibar; Vhat[ci] = vhat
        Sig[ci] = samp_hat; Om[ci] = omega_hat
        print(f"  client {ci+1}/{len(clients)} '{c}' n={len(base)} "
              f"shift={c in shift_clients} ({time.time()-t0:.1f}s)", flush=True)
        if probe:
            print("PROBE phibar:", np.round(phibar, 4))
            print("PROBE vhat  :", np.round(vhat, 6))
            return

    # server-side per-feature meta-analysis
    feats = []
    pvals = []
    for j in range(d):
        yj, vj = Y[:, j], Vhat[:, j]
        t2 = E.reml_tau2(yj, vj)
        vbar = float(np.mean(vj))
        I2 = t2 / (t2 + vbar) if (t2 + vbar) > 0 else 0.0
        lo, hi = E.qprofile_tau2_ci(yj, vj)
        I2lo = lo / (lo + vbar) if (lo + vbar) > 0 else 0.0
        I2hi = hi / (hi + vbar) if (hi + vbar) > 0 else 0.0
        _, _, pQ = E.cochran_Q(yj, vj)
        naive = float(np.std(yj, ddof=1))
        feats.append(dict(feature=FEATURES[j], tau2=t2, I2=I2, I2lo=I2lo,
                          I2hi=I2hi, pQ=pQ, naive=naive,
                          injected=bool(FEATURES[j] in SHIFT_FEATURES)))
        pvals.append(pQ)
    rej, adj = E.__dict__.get("benjamini_hochberg", None), None
    # BH from meta_pipeline is elsewhere; inline here
    p = np.array(pvals); m = p.size; order = np.argsort(p)
    adj_sorted = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    padj = np.empty(m); padj[order] = np.clip(adj_sorted, 0, 1)
    mx = max(f["naive"] for f in feats) or 1.0
    for f_, pa in zip(feats, padj):
        f_["p_adj"] = float(pa)
        f_["flag_fedhetx"] = bool(pa <= 0.05)
        f_["naive_norm"] = f_["naive"] / mx

    # calibrated null: reference Q against the distribution it actually has once
    # the plug-in v_hat noise is replayed, then BH on those p-values.
    cal = calibrated_flags(Y, Sig, Om, R, B, alpha=0.05, seed=0)
    for j, f_ in enumerate(feats):
        f_["p_cal"] = float(cal["p_cal"][j])
        f_["p_adj_cal"] = float(cal["p_adj_cal"][j])
        f_["flag_cal"] = bool(cal["flag_cal"][j])

    out = dict(
        config=dict(dataset="adult", client_key="occupation",
                    K=len(clients), clients=clients,
                    shift_clients=sorted(shift_clients),
                    shift_features=SHIFT_FEATURES, shift_scale=shift_scale,
                    per_client=per_client, background=background,
                    nsamples=nsamples, R=R, B=B,
                    model="HistGradientBoosting",
                    acc_insample=float(model.score(X.values, y)),
                    acc_heldout=acc_heldout),
        features=feats, runtime_s=time.time() - t0,
        Y=Y.tolist(), Vhat=Vhat.tolist(),
        Sigma=Sig.tolist(), Omega=Om.tolist())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    if a.probe:
        run(probe=True)
    else:
        res = run()
        resdir = os.path.join(here, "..", "results")
        json.dump(res, open(os.path.join(resdir, "adult_real.json"), "w"), indent=2)
        print("\nSaved results/adult_real.json  (runtime %.1fs)" % res["runtime_s"])
        for f in res["features"]:
            tag = "INJECTED" if f["injected"] else "        "
            print(f"  {f['feature']:16s} {tag} I2={f['I2']:.3f}"
                  f"[{f['I2lo']:.2f},{f['I2hi']:.2f}] naive={f['naive_norm']:.2f} "
                  f"p_adj={f['p_adj']:.4f} flag={f['flag_fedhetx']} | "
                  f"p_adj_cal={f['p_adj_cal']:.4f} flag_cal={f['flag_cal']}")
