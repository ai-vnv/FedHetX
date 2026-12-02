"""
Near-oracle check: is capital-gain GENUINELY heterogeneous in explanation space?

The paper's flagship claim is that capital-gain's cross-client disagreement is
"almost entirely finite-sample noise" (I2 = 0.01, correctly not flagged). The raw
data says the opposite is plausible: the fraction of nonzero capital-gain ranges
3.5% -> 13.5% across the 10 occupation clients (Kruskal-Wallis p ~ 2e-150).

This script estimates each client's POPULATION-LEVEL attribution theta_k for
capital-gain nearly noiselessly: mean|SHAP| over a large explained sample
(per_client=200 instead of the audit's 25) with R reseeds to measure the residual
explainer-noise floor. If the spread of theta_k across clients dwarfs the
within-client noise, capital-gain's heterogeneity is real and the paper's
"correctly declines to flag" verdict was a false negative, not a success.

No injected shift is applied (we want the natural federation).
Output: results/capgain_oracle.json
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import shap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_data_experiment as RD

PER_CLIENT = 200
R = 3
NSAMPLES = 100
BACKGROUND = 30


def main(seed=0):
    rng = np.random.default_rng(seed)
    X, y, occ = RD.load_adult()
    d = len(RD.FEATURES)
    j_cg = RD.FEATURES.index("capital-gain")

    hp = dict(max_depth=4, max_iter=150, learning_rate=0.1, random_state=0)
    model = HistGradientBoostingClassifier(**hp).fit(X.values, y)
    f = lambda A: model.predict_proba(A)[:, 1]

    bg_idx = rng.choice(len(X), size=BACKGROUND, replace=False)
    explainer = shap.KernelExplainer(f, X.values[bg_idx])

    clients = list(occ.value_counts().index[:10])
    t0 = time.time()
    out_clients = []
    for ci, c in enumerate(clients):
        idx = np.where(occ.values == c)[0]
        base = X.values[idx]
        take = min(PER_CLIENT, len(base))
        exp_idx = rng.choice(len(base), size=take, replace=False)
        Xexp = base[exp_idx]
        runs = np.array([RD.mean_abs_shap(explainer, Xexp, NSAMPLES,
                                          seed=5000 * ci + r) for r in range(R)])
        theta_hat = runs.mean(axis=0)          # (d,)
        noise_sd = runs.std(axis=0, ddof=1)    # explainer-noise floor at this size
        frac_nz = float((base[:, j_cg] > 0).mean())
        out_clients.append(dict(
            client=c, n=len(base), explained=take,
            theta_cg=float(theta_hat[j_cg]),
            noise_sd_cg=float(noise_sd[j_cg]),
            frac_nonzero_cg=frac_nz,
            theta_all={RD.FEATURES[k]: float(theta_hat[k]) for k in range(d)}))
        print(f"  {c:20s} theta_cg={theta_hat[j_cg]:.5f} "
              f"(explainer sd {noise_sd[j_cg]:.5f}) frac_nz={frac_nz:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    th = np.array([c_["theta_cg"] for c_ in out_clients])
    ns = np.array([c_["noise_sd_cg"] for c_ in out_clients])
    fr = np.array([c_["frac_nonzero_cg"] for c_ in out_clients])
    between_sd = float(th.std(ddof=1))
    typical_noise = float(np.median(ns) / np.sqrt(R))   # sd of the R-averaged theta_hat
    # crude I2 at the population level: between-variance vs residual noise variance
    tau2_lb = max(between_sd**2 - typical_noise**2, 0.0)
    I2_pop = tau2_lb / (tau2_lb + typical_noise**2) if (tau2_lb + typical_noise**2) > 0 else 0.0
    corr = float(np.corrcoef(th, fr)[0, 1])
    summary = dict(
        theta_cg_min=float(th.min()), theta_cg_max=float(th.max()),
        theta_cg_ratio=float(th.max() / max(th.min(), 1e-12)),
        between_client_sd=between_sd, typical_noise_sd=typical_noise,
        snr=float(between_sd / typical_noise) if typical_noise > 0 else np.inf,
        I2_population_approx=float(I2_pop),
        corr_theta_fracnonzero=corr)
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(dict(config=dict(per_client=PER_CLIENT, R=R, nsamples=NSAMPLES,
                               background=BACKGROUND, seed=seed),
                   clients=out_clients, summary=summary),
              open(os.path.join(here, "..", "results", "capgain_oracle.json"), "w"),
              indent=2)
    print("\n=== capital-gain population-level check ===")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
