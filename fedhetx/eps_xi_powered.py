"""
Properly powered version of the eps-xi independence check (measure_eps_xi.py).

The B=14 run could not distinguish "no violation" from "no power": under exact
independence E|r| ~ sqrt(2/(pi*(B-1))) = 0.221 at B=14, and we observed 0.213.
This reruns the same crossed two-way layout at B=60 resamples (null E|r| = 0.116)
and adds inference the original lacked:

  * per-feature permutation p-value for r_j = corr(|eps_b|, sd_s(phi[b,:]))
    (20,000 permutations of the xi-sd vector, two-sided), BH-adjusted;
  * a pooled test: observed mean_j |r_j| against its permutation null.

Same client, model, explainer and budget as the paper's Adult audit, so the
result speaks to the configuration actually reported.

Writes results/eps_xi_powered.json. Runtime ~ B*R = 480 KernelSHAP calls.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
import shap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_data_experiment import load_adult, FEATURES
from sklearn.ensemble import HistGradientBoostingClassifier

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
N_PERM = 20_000


def measure_phi(client_rank=0, B=60, R=8, m=100, per_client=25, background=30,
                seed=0):
    rng = np.random.default_rng(seed)
    X, y, occ = load_adult()
    model = HistGradientBoostingClassifier(max_depth=4, max_iter=150,
                                           learning_rate=0.1,
                                           random_state=0).fit(X.values, y)
    f = lambda A: model.predict_proba(A)[:, 1]
    bg = X.values[rng.choice(len(X), background, replace=False)]
    ex = shap.KernelExplainer(f, bg)

    def mabs(A, s):
        np.random.seed(s)
        sv = ex.shap_values(A, nsamples=m, silent=True)
        sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
        if sv.ndim == 3:
            sv = sv[:, :, -1]
        return np.abs(sv).mean(axis=0)

    client = list(occ.value_counts().index)[client_rank]
    base = X.values[np.where(occ.values == client)[0]]
    d = len(FEATURES)

    phi = np.zeros((B, R, d))
    t0 = time.time()
    for b in range(B):
        idx = rng.choice(len(base), min(per_client, len(base)), replace=True)
        Db = base[idx]
        for s in range(R):
            phi[b, s] = mabs(Db, 10_000 * b + s)
        el = time.time() - t0
        print(f"  resample {b+1}/{B}  ({el/ (b+1):.1f}s each, "
              f"~{el/(b+1)*(B-b-1)/60:.1f} min left)", flush=True)
    return phi, client


def analyse(phi, client, B, R, m, per_client, seed=0):
    rng = np.random.default_rng(seed + 1)
    d = phi.shape[2]
    eps = phi.mean(axis=1) - phi.mean(axis=(0, 1))     # (B, d): |->  eps_b per feature
    xisd = phi.std(axis=1, ddof=1)                     # (B, d): within-resample xi sd

    r_obs = np.zeros(d)
    for j in range(d):
        a, s = np.abs(eps[:, j]), xisd[:, j]
        r_obs[j] = 0.0 if (a.std() < 1e-15 or s.std() < 1e-15) \
            else np.corrcoef(a, s)[0, 1]

    # permutation null: shuffle the xi-sd vector within each feature
    perm_r = np.zeros((N_PERM, d))
    for p in range(N_PERM):
        for j in range(d):
            s = xisd[rng.permutation(len(xisd)), j]
            a = np.abs(eps[:, j])
            perm_r[p, j] = 0.0 if (a.std() < 1e-15 or s.std() < 1e-15) \
                else np.corrcoef(a, s)[0, 1]

    p_feat = ((np.abs(perm_r) >= np.abs(r_obs)[None, :]).sum(axis=0) + 1) \
        / (N_PERM + 1)

    # BH adjustment
    order = np.argsort(p_feat)
    p_bh = np.empty(d)
    prev = 1.0
    for rank in range(d - 1, -1, -1):
        j = order[rank]
        prev = min(prev, p_feat[j] * d / (rank + 1))
        p_bh[j] = prev

    # pooled test on mean |r|
    pooled_obs = float(np.abs(r_obs).mean())
    pooled_null = np.abs(perm_r).mean(axis=1)
    p_pooled = float(((pooled_null >= pooled_obs).sum() + 1) / (N_PERM + 1))
    e_abs_r_null = float(np.sqrt(2 / (np.pi * (len(xisd) - 1))))

    feats = [dict(feature=FEATURES[j],
                  r=float(r_obs[j]),
                  p_perm=float(p_feat[j]),
                  p_bh=float(p_bh[j]),
                  hetero_ratio=float(xisd[:, j].max() / max(xisd[:, j].min(), 1e-12)),
                  xi_sd_mean=float(xisd[:, j].mean()),
                  eps_sd=float(eps[:, j].std(ddof=1)))
             for j in range(d)]
    return dict(config=dict(client=client, B=B, R=R, m=m,
                            per_client=per_client, n_perm=N_PERM),
                features=feats,
                pooled=dict(mean_abs_r=pooled_obs,
                            null_expected_mean_abs_r=e_abs_r_null,
                            p_perm=p_pooled))


def run(B=60, R=8, m=100, per_client=25, seed=0):
    phi, client = measure_phi(B=B, R=R, m=m, per_client=per_client, seed=seed)
    res = analyse(phi, client, B, R, m, per_client, seed=seed)
    np.save(os.path.join(RES, "eps_xi_powered_phi.npy"), phi)
    json.dump(res, open(os.path.join(RES, "eps_xi_powered.json"), "w"), indent=2)

    print(f"\nclient='{client}'  B={B} x R={R}  KernelSHAP m={m}  "
          f"perms={N_PERM}")
    print(f"{'feature':16s} {'r':>8s} {'p_perm':>8s} {'p_BH':>8s} {'max/min':>8s}")
    for o in res["features"]:
        print(f"{o['feature']:16s} {o['r']:>8.3f} {o['p_perm']:>8.4f} "
              f"{o['p_bh']:>8.4f} {o['hetero_ratio']:>8.2f}")
    pl = res["pooled"]
    print(f"\npooled mean|r| = {pl['mean_abs_r']:.3f}  "
          f"(null E|r| = {pl['null_expected_mean_abs_r']:.3f})  "
          f"p = {pl['p_perm']:.4f}")
    return res


if __name__ == "__main__":
    run()
