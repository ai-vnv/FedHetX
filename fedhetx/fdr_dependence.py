"""
Tier 2.3 -- FDR validity under feature dependence.

Benjamini-Hochberg controls FDR under independence or positive regression
dependence (PRDS). Attribution vectors across features of one model are
dependent by construction, and the dependence is not guaranteed to be positive.
Benjamini-Yekutieli (BY) controls FDR under ARBITRARY dependence at the cost of
a log factor: p_adj^BY = p_adj^BH * H(m), H(m) = sum_{i=1..m} 1/i.

We do two things:
  1. Report how many flags change on the real audits if BY replaces BH.
  2. Estimate the REALISED FDR of BH under the paper's own generative model with
     CORRELATED features (so BH's assumption is actually violated), to see
     whether BH is in fact anti-conservative here.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def bh(p, alpha=0.05):
    p = np.asarray(p, float); m = p.size; o = np.argsort(p)
    adj = np.empty(m)
    adj[o] = np.clip(np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1], 0, 1)
    return adj <= alpha, adj


def by(p, alpha=0.05):
    p = np.asarray(p, float); m = p.size
    H = np.sum(1.0 / np.arange(1, m + 1))
    rej, adj = bh(p * H, alpha)          # BY = BH on p*H(m)
    return adj <= alpha, adj


def compare_on(path, key="features"):
    r = json.load(open(os.path.join(RES, path)))
    F = r[key]
    p = np.array([f["pQ"] for f in F])
    rb, _ = bh(p); ry, _ = by(p)
    names = [f.get("feature", f.get("region")) for f in F]
    lost = [n for n, a, b in zip(names, rb, ry) if a and not b]
    return dict(dataset=path, m=len(F), bh_flags=int(rb.sum()),
                by_flags=int(ry.sum()), lost_under_by=lost)


def realised_fdr_under_correlation(rho_feat=0.7, reps=300, K=20, d=20, n_h=6,
                                   tau2=0.05, seed=5):
    """
    Simulate CORRELATED features (equicorrelated random effects and noise across
    features), so BH's independence/PRDS premise is violated, and measure the
    realised FDR of BH at alpha=0.05.
    """
    rng = np.random.default_rng(seed)
    fdr_bh, fdr_by = [], []
    L = np.linalg.cholesky((1 - rho_feat) * np.eye(d) + rho_feat * np.ones((d, d)))
    for _ in range(reps):
        t2v = np.zeros(d); S = set(rng.choice(d, n_h, replace=False).tolist())
        for j in S: t2v[j] = tau2
        v = np.clip(rng.normal(0.03, 0.01, size=(K, d)), 1e-4, None)
        # correlated across features: common factor via Cholesky
        eta = (rng.standard_normal((K, d)) @ L.T) * np.sqrt(t2v)
        eps = (rng.standard_normal((K, d)) @ L.T) * np.sqrt(v)
        Y = eta + eps
        p = np.array([E.cochran_Q(Y[:, j], v[:, j])[2] for j in range(d)])
        for fn, acc in ((bh, fdr_bh), (by, fdr_by)):
            rej, _ = fn(p)
            disc = int(rej.sum())
            false = int(sum(1 for j in range(d) if rej[j] and j not in S))
            acc.append(false / disc if disc else 0.0)
    return dict(rho_feature=rho_feat, alpha=0.05,
                realised_fdr_bh=float(np.mean(fdr_bh)),
                realised_fdr_by=float(np.mean(fdr_by)))


if __name__ == "__main__":
    print("1) Flags lost if BY replaces BH on the real audits")
    out = []
    for f in ("adult_real.json", "mnist_fedavg_ig.json"):
        if os.path.exists(os.path.join(RES, f)):
            c = compare_on(f); out.append(c)
            print(f"   {f:26s} m={c['m']:>3}  BH={c['bh_flags']:>2}  BY={c['by_flags']:>2}"
                  f"  lost under BY: {c['lost_under_by']}")

    print("\n2) Realised FDR of BH when features ARE dependent (alpha=0.05)")
    for rho in (0.0, 0.7):
        r = realised_fdr_under_correlation(rho_feat=rho)
        out.append(r)
        print(f"   feature corr={rho:>3.1f}  realised FDR: BH={r['realised_fdr_bh']:.3f}"
              f"   BY={r['realised_fdr_by']:.3f}"
              f"   {'-> BH controlled' if r['realised_fdr_bh'] <= 0.06 else '-> BH INFLATED'}")
    json.dump(out, open(os.path.join(RES, "fdr_dependence.json"), "w"), indent=2)
    print("\nsaved results/fdr_dependence.json")
