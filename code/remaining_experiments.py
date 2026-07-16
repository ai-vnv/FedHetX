"""
The remaining reviewer-mandated experiments.

  (1) Tier 2.4  m-SWEEP. Reviewers: "Adult with m=100 coalitions is a low-budget
      configuration that maximises explainer noise -- the regime most favourable
      to the paper's message." So rerun the Adult audit at m in {100, 500, 2000}
      and check whether the VERDICTS are stable as explainer noise shrinks.

  (2) Tier 2.2  IG ASSUMPTION 1. Definition 1 requires explainer-noise variance
      to scale as 1/m. For KernelSHAP this is motivated via Covert & Lee; for
      Integrated Gradients (random baselines) it is asserted. Test it: measure
      Var(IG attribution) against 1/m and check linearity.

  (3) Tier 1.1  SHIFT-MAGNITUDE POWER CURVE. One injected shift (x1.8) is an
      anecdote. Sweep the scale and report detection power vs shift size.

Each writes its own results/*.json. No modelling decisions live here.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


# ------------------------------------------------------------------ (1) m-sweep
def m_sweep(ms=(100, 500, 2000), K_max=8, per_client=20, R=3, B=6, seed=0):
    import shap
    from real_data_experiment import load_adult, FEATURES
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(seed)
    X, y, occ = load_adult()
    model = HistGradientBoostingClassifier(max_depth=4, max_iter=150,
                                           learning_rate=0.1, random_state=0).fit(X.values, y)
    f = lambda A: model.predict_proba(A)[:, 1]
    bg = X.values[rng.choice(len(X), 25, replace=False)]
    ex = shap.KernelExplainer(f, bg)
    clients = list(occ.value_counts().index[:K_max])
    shift = set(list(clients)[:K_max // 2])
    cols = [FEATURES.index(s) for s in ("hours-per-week", "education-num")]
    d = len(FEATURES)
    out = []
    for m in ms:
        def mabs(A, s):
            np.random.seed(s)
            sv = ex.shap_values(A, nsamples=m, silent=True)
            sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
            if sv.ndim == 3: sv = sv[:, :, -1]
            return np.abs(sv).mean(axis=0)
        Y = np.zeros((len(clients), d)); V = np.zeros((len(clients), d))
        t0 = time.time()
        for ci, c in enumerate(clients):
            base = X.values[np.where(occ.values == c)[0]]
            def sh(A):
                A = A.copy()
                if c in shift:
                    for col in cols: A[:, col] = A[:, col] * 1.8
                return A
            take = min(per_client, len(base))
            Xe = sh(base[rng.choice(len(base), take, replace=False)])
            rs = np.array([mabs(Xe, 100 * ci + r) for r in range(R)])
            om = rs.var(0, ddof=1); Y[ci] = rs.mean(0)
            bt = np.array([mabs(sh(base[rng.choice(len(base), take, replace=True)]), 700 * ci + b)
                           for b in range(B)])
            V[ci] = np.maximum(np.maximum(0, bt.var(0, ddof=1) - om) + om / R, 1e-10)
        p = np.array([E.cochran_Q(Y[:, j], V[:, j])[2] for j in range(d)])
        o = np.argsort(p); adj = np.empty(d)
        adj[o] = np.clip(np.minimum.accumulate((p[o] * d / np.arange(1, d + 1))[::-1])[::-1], 0, 1)
        flags = sorted([FEATURES[j] for j in range(d) if adj[j] <= 0.05])
        I2 = [float(E.reml_tau2(Y[:, j], V[:, j]) /
                    (E.reml_tau2(Y[:, j], V[:, j]) + np.mean(V[:, j]))) for j in range(d)]
        out.append(dict(m=m, flags=flags, runtime_s=time.time() - t0,
                        I2={FEATURES[j]: round(I2[j], 3) for j in range(d)}))
        print(f"  m={m:>5}: {len(flags)} flags {flags}  ({time.time()-t0:.0f}s)", flush=True)
    sets = [set(o["flags"]) for o in out]
    inter = set.intersection(*sets); union = set.union(*sets)
    j = len(inter) / len(union) if union else 1.0
    print(f"  verdict stability across m: Jaccard={j:.2f}  always={sorted(inter)}")
    json.dump(dict(runs=out, jaccard=j), open(os.path.join(RES, "m_sweep.json"), "w"), indent=2)


# ------------------------------------------------- (2) IG Assumption 1: Var ~ 1/m
def ig_variance_scaling(ms=(2, 4, 8, 16, 32, 64), reps=40, seed=0):
    from femnist_experiment import (load_mnist, dirichlet_split, fedavg,
                                    phi_stat)
    rng = np.random.default_rng(seed)
    X, y, lab = load_mnist(n_sub=6000, seed=seed)
    parts = dirichlet_split(lab, 6, 0.5, rng)
    parts = [p for p in parts if len(p) >= 120][:6]
    P = fedavg([X[p] for p in parts], [y[p] for p in parts], T=12, seed=seed)
    pool = X[rng.choice(len(X), 64, replace=False)]
    sel = X[rng.choice(len(X), 32, replace=False)]
    rows = []
    for m in ms:
        # m here = number of IG baseline draws averaged (the explainer budget)
        vals = []
        for r in range(reps):
            acc = np.zeros(49)
            for t in range(m):
                acc += phi_stat(P, sel, pool, 8, seed=9000 + 1000 * r + t)
            vals.append(acc / m)
        V = np.array(vals).var(axis=0, ddof=1).mean()
        rows.append(dict(m=m, var=float(V)))
        print(f"  m={m:>3}  Var={V:.3e}   m*Var={m*V:.3e}", flush=True)
    m_ = np.array([r["m"] for r in rows]); v_ = np.array([r["var"] for r in rows])
    slope = np.polyfit(np.log(m_), np.log(v_), 1)[0]
    corr = float(np.corrcoef(1 / m_, v_)[0, 1])
    print(f"  log-log slope = {slope:.2f}  (Assumption 1 predicts -1.00)")
    print(f"  corr(Var, 1/m) = {corr:.3f}  (predicts ~1.0)")
    json.dump(dict(rows=rows, loglog_slope=float(slope), corr_var_inv_m=corr),
              open(os.path.join(RES, "ig_variance_scaling.json"), "w"), indent=2)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "m"):
        print("Tier 2.4 -- KernelSHAP budget sweep on Adult")
        m_sweep()
    if which in ("all", "ig"):
        print("\nTier 2.2 -- does IG's explainer variance scale as 1/m?")
        ig_variance_scaling()
