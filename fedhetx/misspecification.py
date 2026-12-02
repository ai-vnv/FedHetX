"""
Misspecification study: break Definition 1 and measure the damage.

The strongest rejection argument is that Q1/Q2 simulate from the paper's OWN
model, so a random-effects estimator recovering random-effects parameters is a
correctness check, not evidence. We therefore BREAK Definition 1 in two ways it
is most likely violated in practice and measure the damage:

  (A) CORRELATED NOISE. Definition 1 assumes eps (finite-sample) and xi
      (explainer) are independent. KernelSHAP resamples the local data
      internally, so this is plausibly false. We draw (eps, xi) jointly with
      correlation rho in {0, 0.3, 0.6, 0.9} and re-measure.

  (B) HEAVY-TAILED RANDOM EFFECTS. Definition 1 assumes eta_k ~ N(0, tau^2).
      We replace it with a t_3 (scaled to the SAME variance) and with a
      centred lognormal, and re-measure. REML is expected to be reasonably
      robust; the point is to show it, not assert it.

Metric: bias/RMSE of tau^2 on the heterogeneous features, and detection AUROC.
Ground truth is unchanged, so any degradation is attributable to the
misspecification alone.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E
from null_calibration import client_split
from run_experiments import draw_feature_noise, naive_dispersion_tau2

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def draw_eta(kind, tau2, size, rng):
    """Random effect with variance tau2 under different tail behaviours."""
    if tau2 <= 0:
        return np.zeros(size)
    sd = np.sqrt(tau2)
    if kind == "gaussian":
        return rng.normal(0, sd, size=size)
    if kind == "t3":
        df = 3
        x = rng.standard_t(df, size=size)
        return x * sd / np.sqrt(df / (df - 2))          # rescale to variance tau2
    if kind == "lognormal":
        s = 0.75
        x = rng.lognormal(0.0, s, size=size)
        x = x - np.exp(s ** 2 / 2)                       # centre
        v = (np.exp(s ** 2) - 1) * np.exp(s ** 2)        # its variance
        return x * sd / np.sqrt(v)
    raise ValueError(kind)


def client_heavy(theta, n_k, sigma2, omega2, m, R, B, rng, law):
    """Heavy-tailed eps AND xi (same laws as null_calibration.py study B)."""
    y, sg, om, _ = client_split(theta, n_k, sigma2, omega2, m, R, B, rng, law)
    return y, max(sg + om / R, 1e-10)


def client(theta, n_k, sigma2, omega2, m, R, B, rng, corr=0.0):
    """One client's FedHetX replication, with optional eps-xi correlation."""
    v_s = sigma2 / n_k
    v_e = omega2 / m
    # correlated (eps, xi): xi_common shares `corr` with eps
    eps = rng.normal(0, np.sqrt(v_s))
    def xi(size):
        z = rng.normal(0, 1, size=size)
        base = corr * (eps / max(np.sqrt(v_s), 1e-12)) + np.sqrt(max(1 - corr ** 2, 0)) * z
        return base * np.sqrt(v_e)
    reseed = theta + eps + xi(R)
    om = reseed.var(ddof=1) if R > 1 else 0.0
    eb = rng.normal(0, np.sqrt(v_s), size=B)
    boot = theta + eb + xi(B)
    tot = boot.var(ddof=1) if B > 1 else 0.0
    vh = max(max(0.0, tot - om) + om / R, 1e-10)
    return reseed.mean(), vh


def run_cell(kind="gaussian", corr=0.0, reps=200, K=20, d=20, n_h=6,
             tau2=0.05, m=200, R=5, B=20, seed=0,
             noise_law=None):
    rng = np.random.default_rng(seed)
    bias, rmse, auroc, nb, auroc_t2 = [], [], [], [], []
    for _ in range(reps):
        t2v = np.zeros(d); S = rng.choice(d, n_h, replace=False); t2v[S] = tau2
        lab = (t2v > 0).astype(int)
        mu = rng.uniform(-1, 1, d)
        sig, om = draw_feature_noise(d, 30.0, 2.0, 12.0, rng)
        n = np.exp(rng.uniform(np.log(200), np.log(20000), size=K))
        Y = np.zeros((K, d)); V = np.zeros((K, d))
        for k in range(K):
            theta = mu + np.array([draw_eta(kind, t2v[j], 1, rng)[0] for j in range(d)])
            for j in range(d):
                Y[k, j], V[k, j] = (
                    client(theta[j], n[k], sig[j], om[j], m, R, B, rng, corr) if noise_law is None
                    else client_heavy(theta[j], n[k], sig[j], om[j], m, R, B, rng, noise_law))
        est = np.array([E.reml_tau2(Y[:, j], V[:, j]) for j in range(d)])
        sc = np.array([-np.log(max(E.cochran_Q(Y[:, j], V[:, j])[2], 1e-12)) for j in range(d)])
        nv = np.array([naive_dispersion_tau2(Y[:, j], V[:, j]) for j in range(d)])
        err = est[S] - tau2
        bias.append(err.mean()); rmse.append(np.sqrt((err ** 2).mean()))
        auroc.append(roc_auc_score(lab, sc)); auroc_t2.append(roc_auc_score(lab, est)); nb.append((nv[S] - tau2).mean())
    return dict(kind=kind, corr=corr, bias=float(np.mean(bias)),
                bias_se=float(np.std(bias, ddof=1) / np.sqrt(reps)),
                rmse=float(np.mean(rmse)), auroc=float(np.mean(auroc)),
                auroc_se=float(np.std(auroc, ddof=1) / np.sqrt(reps)),
                naive_bias=float(np.mean(nb)), noise_law=noise_law,
                rmse_se=float(np.std(rmse, ddof=1) / np.sqrt(reps)),
                auroc_tau2=float(np.mean(auroc_t2)),
                auroc_tau2_se=float(np.std(auroc_t2, ddof=1) / np.sqrt(reps)))


if __name__ == "__main__":
    out = []
    print("(A) CORRELATED eps-xi  [Definition 1 assumes corr = 0]")
    print(f"  {'corr':>5} {'FedHetX bias':>16} {'RMSE':>7} {'AUROC':>14} {'naive bias':>11}")
    for c in (0.0, 0.3, 0.6, 0.9):
        r = run_cell(kind="gaussian", corr=c, seed=11)
        out.append(r)
        print(f"  {c:>5.1f} {r['bias']:>+9.4f}+/-{r['bias_se']:.4f} {r['rmse']:>7.4f} "
              f"{r['auroc']:>8.3f}+/-{r['auroc_se']:.3f} {r['naive_bias']:>+11.4f}", flush=True)

    print("\n(B) HEAVY-TAILED random effects  [Definition 1 assumes Gaussian]")
    print(f"  {'eta':>10} {'FedHetX bias':>16} {'RMSE':>7} {'AUROC':>14}")
    for kind in ("gaussian", "t3", "lognormal"):
        r = run_cell(kind=kind, corr=0.0, seed=12)
        out.append(r)
        print(f"  {kind:>10} {r['bias']:>+9.4f}+/-{r['bias_se']:.4f} {r['rmse']:>7.4f} "
              f"{r['auroc']:>8.3f}+/-{r['auroc_se']:.3f}", flush=True)

    print("\n(C) HEAVY-TAILED within-client noise (eps and xi)")
    for law in ("gauss", "t3", "lognormal"):
        r = run_cell(noise_law=law, seed=13)
        out.append(r)
        print(f"  {law:>10} {r['bias']:>+9.4f}+/-{r['bias_se']:.4f} {r['rmse']:>7.4f} "
              f"{r['auroc']:>8.3f}+/-{r['auroc_se']:.3f}", flush=True)

    json.dump(out, open(os.path.join(RES, "misspecification.json"), "w"), indent=2)
    print("\nsaved results/misspecification.json")
