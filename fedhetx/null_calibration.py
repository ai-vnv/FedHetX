"""
Does the calibrated null actually have its nominal size?  (Supplement S1.)

Three studies, all simulating from Definition 1 with ground truth by
construction:

  A. Size under tau^2 = 0.  Rejection rate of the per-feature heterogeneity
     test at nominal 5%, for the uncorrected chi^2_{K-1} reference and for the
     parametric-bootstrap calibrated reference, across K and across the two
     replication budgets used in the paper.

  B. Robustness of the calibration to non-Gaussian level noise (t_3 and
     lognormal), which is where the chi^2 replicate laws behind the bootstrap
     could fail.

  C. Multiple-testing behaviour: realised false discovery proportion and power
     of the BH-controlled flag set, chi^2 vs calibrated, on a d = 20 federation
     with 6 genuinely heterogeneous features.  This is also the precision /
     recall of the flag set an auditor actually receives.

Output: results/null_calibration.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E                                    # noqa: E402
from calibration import (benjamini_hochberg, simulate_null_Q,   # noqa: E402
                         VAR_FLOOR)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
os.makedirs(RES, exist_ok=True)

ALPHA = 0.05
N_BOOT = 2000


# --------------------------------------------------------------------------- #
#  Client simulation that also returns the variance SPLIT (sigma_hat, omega_hat)
# --------------------------------------------------------------------------- #
def _draw(rng, scale, size, law):
    """Mean-zero draws with variance `scale`, from the requested law."""
    sd = np.sqrt(scale)
    if law == "gauss":
        return rng.normal(0.0, sd, size=size)
    if law == "t3":
        # t_3 standardised to unit variance (Var(t_3) = 3)
        return sd * rng.standard_t(3, size=size) / np.sqrt(3.0)
    if law == "lognormal":
        # lognormal(0, 1) centred and standardised
        z = rng.lognormal(0.0, 1.0, size=size)
        m = np.exp(0.5)
        s = np.sqrt((np.exp(1.0) - 1.0) * np.exp(1.0))
        return sd * (z - m) / s
    raise ValueError(law)


def client_split(theta_k, n_k, sigma2_samp, omega2, m, R, B, rng, law="gauss"):
    """One client's replication, returning (phibar, sigma_hat, omega_hat, v_true)."""
    v_samp = sigma2_samp / n_k
    v_expl = omega2 / m

    eps_real = _draw(rng, v_samp, (), law)
    phibar_inf = theta_k + eps_real

    reseed = phibar_inf + _draw(rng, v_expl, R, law)
    phibar = reseed.mean()
    omega_hat = reseed.var(ddof=1) if R > 1 else 0.0

    boot = theta_k + _draw(rng, v_samp, B, law) + _draw(rng, v_expl, B, law)
    total_hat = boot.var(ddof=1) if B > 1 else 0.0
    sigma_hat = max(0.0, total_hat - omega_hat)
    return phibar, sigma_hat, omega_hat, v_samp + v_expl / R


def federation(K, tau2, sigma2, omega2, m, R, B, n_range, rng, law="gauss",
               n=None):
    """One synthetic federation, one feature. Returns y, sigma_hat, omega_hat."""
    if n is None:
        n = np.exp(rng.uniform(np.log(n_range[0]), np.log(n_range[1]), size=K))
    mu = float(rng.uniform(-1, 1))
    y = np.zeros(K); sg = np.zeros(K); om = np.zeros(K)
    for k in range(K):
        theta_k = mu + _draw(rng, tau2, (), law) if tau2 > 0 else mu
        y[k], sg[k], om[k] = client_split(
            theta_k, n[k], sigma2, omega2, m, R, B, rng, law)[:3]
    return y, sg, om


def _pvals(y, sg, om, R, B, n_boot, rng):
    """(chi^2 p-value, calibrated p-value) for one feature."""
    from scipy import stats
    K = y.size
    v = np.maximum(sg + om / max(R, 1), VAR_FLOOR)
    w = 1.0 / v
    mu = np.sum(w * y) / np.sum(w)
    Q = float(np.sum(w * (y - mu) ** 2))
    p_chi2 = float(stats.chi2.sf(Q, K - 1))
    Qn = simulate_null_Q(sg, om, R, B, n_boot=n_boot, rng=rng)
    p_cal = float((1.0 + np.sum(Qn >= Q)) / (n_boot + 1.0))
    return p_chi2, p_cal


# --------------------------------------------------------------------------- #
#  A. Size under the null
# --------------------------------------------------------------------------- #
def study_size(Ks=(5, 10, 20, 50), budgets=((5, 20), (3, 6)), reps=1000,
               sigma2=30.0, omega2=2.0, m=200, n_range=(200, 20000),
               n_boot=N_BOOT, seed=101):
    rng = np.random.default_rng(seed)
    rows = []
    for (R, B) in budgets:
        for K in Ks:
            rej_chi2 = 0; rej_cal = 0
            for _ in range(reps):
                y, sg, om = federation(K, 0.0, sigma2, omega2, m, R, B,
                                       n_range, rng)
                p_chi2, p_cal = _pvals(y, sg, om, R, B, n_boot, rng)
                rej_chi2 += p_chi2 <= ALPHA
                rej_cal += p_cal <= ALPHA
            se = np.sqrt(ALPHA * (1 - ALPHA) / reps)
            rows.append(dict(R=R, B=B, K=K, reps=reps,
                             size_chi2=rej_chi2 / reps,
                             size_calibrated=rej_cal / reps,
                             binomial_se=float(se)))
            print(f"  size R={R} B={B} K={K}: chi2={rows[-1]['size_chi2']:.3f} "
                  f"cal={rows[-1]['size_calibrated']:.3f}", flush=True)
    return rows


# --------------------------------------------------------------------------- #
#  B. Robustness of the calibration to non-Gaussian level noise
# --------------------------------------------------------------------------- #
def study_misspecification(laws=("gauss", "t3", "lognormal"), K=20, R=5, B=20,
                           reps=1000, sigma2=30.0, omega2=2.0, m=200,
                           n_range=(200, 20000), n_boot=N_BOOT, seed=202):
    rng = np.random.default_rng(seed)
    rows = []
    for law in laws:
        rej_chi2 = 0; rej_cal = 0
        for _ in range(reps):
            y, sg, om = federation(K, 0.0, sigma2, omega2, m, R, B,
                                   n_range, rng, law=law)
            p_chi2, p_cal = _pvals(y, sg, om, R, B, n_boot, rng)
            rej_chi2 += p_chi2 <= ALPHA
            rej_cal += p_cal <= ALPHA
        rows.append(dict(law=law, K=K, R=R, B=B, reps=reps,
                         size_chi2=rej_chi2 / reps,
                         size_calibrated=rej_cal / reps))
        print(f"  misspec {law}: chi2={rows[-1]['size_chi2']:.3f} "
              f"cal={rows[-1]['size_calibrated']:.3f}", flush=True)
    return rows


# --------------------------------------------------------------------------- #
#  C. FDR / power of the BH flag set  (= precision / recall for an auditor)
# --------------------------------------------------------------------------- #
def study_fdr(K=20, d=20, n_hetero=6, tau2_level=0.05, reps=300,
              R=5, B=20, sigma2_base=30.0, omega2_base=2.0, noise_spread=12.0,
              m=200, n_range=(200, 20000), n_boot=N_BOOT, seed=303, shared_n=False):
    rng = np.random.default_rng(seed)
    acc = {name: dict(fdp=[], power=[], nflag=[])
           for name in ("chi2", "calibrated")}
    for _ in range(reps):
        tau2_vec = np.zeros(d)
        S = rng.choice(d, size=n_hetero, replace=False)
        tau2_vec[S] = tau2_level
        truth = tau2_vec > 0
        s = np.exp(rng.uniform(0.0, np.log(noise_spread), size=d))
        o = np.exp(rng.uniform(0.0, np.log(noise_spread), size=d))
        sigma2_vec = sigma2_base * s
        omega2_vec = omega2_base * o

        p_chi2 = np.zeros(d); p_cal = np.zeros(d)
        # shared_n: one size per client for all features, as in a real federation
        n = (np.exp(rng.uniform(np.log(n_range[0]), np.log(n_range[1]), size=K))
             if shared_n else None)
        for j in range(d):
            y, sg, om = federation(K, tau2_vec[j], sigma2_vec[j], omega2_vec[j],
                                   m, R, B, n_range, rng, n=n)
            p_chi2[j], p_cal[j] = _pvals(y, sg, om, R, B, n_boot, rng)

        for name, p in (("chi2", p_chi2), ("calibrated", p_cal)):
            flag = benjamini_hochberg(p) <= ALPHA
            nf = int(flag.sum())
            fdp = float((flag & ~truth).sum() / nf) if nf else 0.0
            power = float((flag & truth).sum() / truth.sum())
            acc[name]["fdp"].append(fdp)
            acc[name]["power"].append(power)
            acc[name]["nflag"].append(nf)

    out = {}
    for name, a in acc.items():
        out[name] = dict(
            fdr=float(np.mean(a["fdp"])),
            fdr_se=float(np.std(a["fdp"]) / np.sqrt(reps)),
            power=float(np.mean(a["power"])),
            power_se=float(np.std(a["power"]) / np.sqrt(reps)),
            precision=float(1.0 - np.mean(a["fdp"])),
            mean_flags=float(np.mean(a["nflag"])),
        )
    out["config"] = dict(K=K, d=d, n_hetero=n_hetero, tau2_level=tau2_level,
                         reps=reps, R=R, B=B, alpha=ALPHA, n_boot=n_boot)
    return out


if __name__ == "__main__":
    t0 = time.time()
    print("A. size under the null ...", flush=True)
    size = study_size()
    print("B. non-Gaussian level noise ...", flush=True)
    mis = study_misspecification()
    print("C. BH flag-set FDR / power ...", flush=True)
    fdr = study_fdr()
    print("D. BH flag sets with one client size shared by all features ...", flush=True)
    fdr_shared = study_fdr(seed=304, shared_n=True)
    out = dict(alpha=ALPHA, n_boot=N_BOOT, size=size,
               misspecification=mis, fdr=fdr, fdr_shared_sizes=fdr_shared,
               wall_seconds=time.time() - t0)
    with open(os.path.join(RES, "null_calibration.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote results/null_calibration.json in %.0f s" % out["wall_seconds"])
