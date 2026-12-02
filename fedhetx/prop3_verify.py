"""
Numerical verification of the finite-(R,B) plug-in bias theorem for tau^2 (Prop 3).

Claim to verify (DerSimonian-Laird):
  (A) With KNOWN within-client variances v_k, DL is unbiased: E[tau2_hat(v)] = tau2.
  (B) With plug-in v_hat_k = v_k + delta_k (delta from R reseeds + B bootstraps),
      the bias has leading term
          Bias = 1/2 * sum_k E_y[ d2 T / d v_k^2 ] * psi_k + O(min(R,B)^{-3/2}),
      where psi_k = 2(sigma_k+omega_k)^2/(B-1) + 2 omega_k^2 (R-1)/R^2.
      (v_hat = u_hat - (R-1) omega_hat / R before truncation, Var(omega_hat) = 2 omega^2/(R-1).)
  (C) Hence Bias = O(1/min(R,B)); equivalently |Bias| * min(R,B) -> const.

We simulate the full three-level replication pipeline EXACTLY as the released code
builds v_hat (including the max(.,0) truncation), so this tests the real estimator.
"""
from __future__ import annotations
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E

rng = np.random.default_rng(0)


def simulate_once(theta, sigma, omega, R, B, mu=0.0):
    """One federation draw -> (y_k, v_hat_k, v_true_k)."""
    K = len(theta)
    y = np.empty(K); vhat = np.empty(K); vtrue = np.empty(K)
    for k in range(K):
        eps = rng.normal(0, np.sqrt(sigma[k]))            # one sampling deviation
        xis = rng.normal(0, np.sqrt(omega[k]), R)         # R reseeds (same data)
        phibar = theta[k] + eps + xis.mean()
        omega_hat = xis.var(ddof=1) if R > 1 else 0.0
        # B bootstraps: fresh resample (eps^b) + fresh seed (xi'^b)
        boots = theta[k] + rng.normal(0, np.sqrt(sigma[k]), B) \
                         + rng.normal(0, np.sqrt(omega[k]), B)
        u_hat = boots.var(ddof=1) if B > 1 else 0.0
        samp_hat = max(0.0, u_hat - omega_hat)
        vhat[k] = max(samp_hat + omega_hat / R, 1e-10)
        vtrue[k] = sigma[k] + omega[k] / R
        y[k] = phibar
    return y, vhat, vtrue


def psi_k(sigma, omega, R, B):
    return 2 * (sigma + omega) ** 2 / (B - 1) + 2 * omega ** 2 * (R - 1) / R ** 2


def d2T_dvk2(y, v, k, h_rel=1e-3):
    """Numerical 2nd derivative of DL tau2 estimate wrt v_k (interior, no trunc)."""
    def T(vv):
        w = 1.0 / vv
        mu = np.sum(w * y) / np.sum(w)
        Q = np.sum(w * (y - mu) ** 2)
        C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
        return (Q - (len(y) - 1)) / C           # UNtruncated (interior regime)
    h = h_rel * v[k]
    vp = v.copy(); vp[k] += h
    vm = v.copy(); vm[k] -= h
    return (T(vp) - 2 * T(v) + T(vm)) / h ** 2


def main(reps=40000, regime="interior", tag=""):
    # regime controls whether the max(.,0) truncation in v_hat binds:
    #   "interior"   : sigma >> omega  -> truncation ~never fires (theorem's scope)
    #   "boundary"   : sigma ~ omega   -> truncation dominates (theorem breaks)
    K = 20
    base_rng = np.random.default_rng(123)
    if regime == "clean":
        # BOTH truncations inactive: tau^2 large (kills tau2-at-0 trunc) AND
        # sigma large vs replication noise (kills vhat max(.,0) trunc).
        tau2 = 0.50
        sigma = base_rng.uniform(0.30, 0.60, K)
        omega = base_rng.uniform(0.02, 0.06, K)
    elif regime == "interior":
        tau2 = 0.05
        sigma = base_rng.uniform(0.30, 0.60, K)   # sampling-noise var, bounded from 0
        omega = base_rng.uniform(0.02, 0.06, K)   # explainer-noise var, small
    else:  # boundary
        tau2 = 0.05
        sigma = base_rng.uniform(0.02, 0.06, K)
        omega = base_rng.uniform(0.02, 0.06, K)
    mu = 0.0
    print(f"--- regime={regime} {tag} (sigma~[{sigma.min():.2f},{sigma.max():.2f}], "
          f"omega~[{omega.min():.2f},{omega.max():.2f}]) ---")

    # predicted leading constant: 1/2 sum_k E_y[d2T/dvk2] * psi_k  (E_y by MC)
    vtrue = sigma + omega  # with R=... careful: vtrue depends on R via omega/R
    configs = [(3, 6), (5, 10), (8, 16), (12, 24), (20, 40)]

    out = {"K": K, "tau2": tau2, "reps": reps, "rows": []}
    # Estimate E_y[d2T/dvk2] once at each R (vtrue changes with R through omega/R)
    for (R, B) in configs:
        vt = sigma + omega / R
        # Monte-Carlo the plug-in bias AND the oracle (known-v) bias
        biases = []; oracle_biases = []
        d2_accum = np.zeros(K)
        for _ in range(reps):
            th = mu + rng.normal(0, np.sqrt(tau2), K)
            y, vhat, _ = simulate_once(th, sigma, omega, R, B, mu)
            t2_plug = E.dl_tau2(y, vhat)
            t2_oracle = E.dl_tau2(y, vt)
            biases.append(t2_plug - tau2)
            oracle_biases.append(t2_oracle - tau2)
        # E_y[d2T/dvk2]: separate MC over y with known v (cheaper, no replication)
        for _ in range(reps):
            th = mu + rng.normal(0, np.sqrt(tau2), K)
            y = th + rng.normal(0, np.sqrt(vt))
            for k in range(K):
                d2_accum[k] += d2T_dvk2(y, vt, k)
        Ed2 = d2_accum / reps
        psi = psi_k(sigma, omega, R, B)
        pred_bias = 0.5 * np.sum(Ed2 * psi)
        obs_bias = float(np.mean(biases))
        oracle_bias = float(np.mean(oracle_biases))
        se = float(np.std(biases) / np.sqrt(reps))
        out["rows"].append(dict(
            R=R, B=B, minRB=min(R, B),
            obs_bias=obs_bias, obs_bias_se=se,
            oracle_bias=oracle_bias,
            predicted_leading_bias=float(pred_bias),
            obs_times_minRB=obs_bias * min(R, B),
            pred_times_minRB=float(pred_bias) * min(R, B)))
        print(f"R={R:2d} B={B:2d} | obs bias={obs_bias:+.5f}(se {se:.5f}) "
              f"oracle={oracle_bias:+.5f} | predicted={pred_bias:+.5f} | "
              f"obs*min={obs_bias*min(R,B):+.4f} pred*min={pred_bias*min(R,B):+.4f}",
              flush=True)

    out["regime"] = regime
    out["sigma"] = sigma.tolist(); out["omega"] = omega.tolist()
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=40000)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    results = {}
    for regime in ["clean", "interior", "boundary"]:
        results[regime] = main(reps=a.reps, regime=regime)
        print()
    json.dump(results, open(os.path.join(here, "..", "results", "prop3_verify.json"), "w"),
              indent=2)
    print("Saved results/prop3_verify.json")
    print("Checks: (A) oracle bias ~ 0; (B) interior: predicted ~ observed & "
          "obs*min ~ const; (C) boundary: truncation bias, ~flat -> theorem needs "
          "sigma bounded from 0.")
