"""
The most important open item: does KernelSHAP actually induce eps-xi correlation,
and if so, how much?

Definition 1 assumes the finite-sample noise eps (which data you hold) and the
explainer noise xi (the explainer's internal randomness) are INDEPENDENT. The
misspecification sweep shows FedHetX degrades to naive-baseline detection
(AUROC 0.64) at correlation 0.9. So the paper's validity hinges on where our own
explainer actually sits on that curve. We have never measured it. This does.

DESIGN (a crossed two-way layout):
  For one client's data D, draw B bootstrap resamples D*_1..D*_B.
  For each resample b, run the explainer under R independent seeds s.
      phi[b, s] = mean-|SHAP| on D*_b with seed s
  Under Definition 1 (phi = theta + eps_b + xi_bs with eps ⊥ xi):
    * the explainer-noise spread within a resample, sd_s(phi[b,:]), must NOT
      depend on b -- xi has the same law whatever data you drew;
    * so corr_b( eps_b , sd_s(phi[b,:]) ) should be ~0, where eps_b is the
      resample's mean deviation, mean_s(phi[b,:]) - grand mean.
  A non-zero correlation is direct evidence that xi's scale is data-dependent,
  i.e. that eps and xi are NOT independent -- the assumption is violated.

We report, per feature: that correlation, and the b-to-b spread of the
within-resample explainer sd (a "heteroskedasticity ratio" max/min). Both are
model-free diagnostics computed from real KernelSHAP runs.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import shap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_data_experiment import load_adult, FEATURES
from sklearn.ensemble import HistGradientBoostingClassifier

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def run(client_rank=0, B=14, R=8, m=100, per_client=25, background=30, seed=0):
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
    for b in range(B):
        idx = rng.choice(len(base), min(per_client, len(base)), replace=True)
        Db = base[idx]                                  # one bootstrap resample
        for s in range(R):
            phi[b, s] = mabs(Db, 10_000 * b + s)        # R seeds on the SAME data
        print(f"  resample {b+1}/{B}", flush=True)

    out = []
    for j, name in enumerate(FEATURES):
        block = phi[:, :, j]                       # (B, R)
        eps_b = block.mean(axis=1) - block.mean()  # per-resample deviation ~ eps
        xi_sd = block.std(axis=1, ddof=1)          # within-resample explainer sd ~ xi scale
        if xi_sd.std() < 1e-15 or eps_b.std() < 1e-15:
            c = 0.0
        else:
            c = float(np.corrcoef(np.abs(eps_b), xi_sd)[0, 1])
        ratio = float(xi_sd.max() / max(xi_sd.min(), 1e-12))
        out.append(dict(feature=name, corr_absEps_xiSd=c, hetero_ratio=ratio,
                        xi_sd_mean=float(xi_sd.mean()),
                        eps_sd=float(eps_b.std(ddof=1))))
    res = dict(config=dict(client=client, B=B, R=R, m=m, per_client=per_client),
               features=out)
    json.dump(res, open(os.path.join(RES, "eps_xi_correlation.json"), "w"), indent=2)

    print(f"\nclient='{client}'   B={B} resamples x R={R} seeds  (KernelSHAP m={m})")
    print(f"{'feature':16s} {'corr(|eps|, sd_xi)':>19s} {'xi hetero max/min':>18s}")
    for o in out:
        print(f"{o['feature']:16s} {o['corr_absEps_xiSd']:>19.3f} {o['hetero_ratio']:>18.2f}")
    cs = np.array([abs(o["corr_absEps_xiSd"]) for o in out])
    print(f"\nmean |corr| = {cs.mean():.3f}   max |corr| = {cs.max():.3f}")
    print("Interpretation: |corr| ~ 0 supports the independence assumption;")
    print("large |corr| means xi's scale depends on the data draw (violation).")
    return res


if __name__ == "__main__":
    run()
