"""
Calibrated null for the per-feature heterogeneity test.

Why this file exists
--------------------
Cochran's Q with *known* within-client variances is chi^2_{K-1} under the null
tau^2 = 0. FedHetX does not know v_k; it plugs in a replication estimate
v_hat_k built from R reseeds and B bootstraps. Plugging a noisy v_hat into the
weights inflates the dispersion of Q, so the chi^2 reference over-rejects: in
our own synthetic null study the uncorrected test rejected at 17% against a
nominal 5% (K=20, R=5, B=20). A Benjamini-Hochberg step does *not* repair this
-- BH controls FDR only when the null marginals are (super-)uniform, so feeding
it anti-conservative p-values yields an uncontrolled procedure.

The fix is to reference Q against the distribution it actually has under the
null *including the plug-in noise*, rather than against chi^2_{K-1}. We do this
with a parametric bootstrap that replays the whole client-side replication
pipeline:

    omega_hat*_k = omega_k * chi^2_{R-1} / (R-1)          (R reseeds)
    u_hat*_k     = (sigma_k + omega_k) * chi^2_{B-1}/(B-1) (B bootstraps)
    v_hat*_k     = max(u_hat*_k - omega_hat*_k, 0) + omega_hat*_k / R
    y*_k         = mu_hat + N(0, sigma_k + omega_k / R)    (null: tau^2 = 0)
    Q*           = sum_k (y*_k - ybar*_w)^2 / v_hat*_k

with (sigma_k, omega_k) replaced by the client-reported (sigma_hat_k,
omega_hat_k). The calibrated p-value is the bootstrap tail probability of the
observed Q.

Protocol consequence
--------------------
Calibration needs the *split* of the within-client variance, not only its sum.
Clients already compute both pieces (Algorithm 1 lines 9-10), so the change is
to report them separately: the payload becomes

    (phibar_k, sigma_hat_k, omega_hat_k, n_k)   ->  3d + 1 floats

instead of (phibar_k, v_hat_k, n_k) -> 2d + 1. Still one message, still zero
extra communication rounds; the server reconstructs
v_hat_k = sigma_hat_k + omega_hat_k / R exactly as before.

Distributional assumption
-------------------------
The chi^2 replicate laws above follow from Assumption 1 (asymptotic normality
of the explainer replicates). That assumption is checked, not asserted:
`fedhetx/null_calibration.py` measures the realised size of this test under
Gaussian, t_3 and lognormal level noise, and reports it in the supplement.
"""
from __future__ import annotations

import numpy as np

VAR_FLOOR = 1e-10          # matches the floor used by the audit scripts
DEFAULT_NBOOT = 20000


def benjamini_hochberg(p):
    """BH step-up adjusted p-values (monotone, clipped to [0, 1])."""
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj_sorted = np.minimum.accumulate(
        (p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(adj_sorted, 0.0, 1.0)
    return out


def _weighted_Q(y, v):
    """Cochran's Q for a (nboot, K) block of draws with per-draw weights."""
    w = 1.0 / v
    sw = w.sum(axis=-1, keepdims=True)
    mu = (w * y).sum(axis=-1, keepdims=True) / sw
    return (w * (y - mu) ** 2).sum(axis=-1)


def simulate_null_Q(sigma_hat, omega_hat, R, B, n_boot=DEFAULT_NBOOT, rng=None):
    """
    Draw `n_boot` values of Q from the null distribution induced by the plug-in
    replication pipeline, given one client's reported variance split.

    Parameters
    ----------
    sigma_hat, omega_hat : (K,) arrays
        Client-reported finite-sample and explainer variance components.
        `sigma_hat` is the bootstrap-differenced component (already truncated at
        zero by the client); `omega_hat` is the reseed variance.
    R, B : int
        Replication budget the clients actually ran.
    """
    rng = np.random.default_rng() if rng is None else rng
    sigma_hat = np.asarray(sigma_hat, dtype=float)
    omega_hat = np.asarray(omega_hat, dtype=float)
    K = sigma_hat.size

    v_true = sigma_hat + omega_hat / max(R, 1)        # Var(phibar_k) under H0
    v_true = np.maximum(v_true, VAR_FLOOR)

    # replicate-variance sampling laws (Assumption 1)
    if R > 1:
        om = omega_hat * rng.chisquare(R - 1, size=(n_boot, K)) / (R - 1)
    else:
        om = np.broadcast_to(omega_hat, (n_boot, K)).copy()
    if B > 1:
        u = (sigma_hat + omega_hat) * rng.chisquare(B - 1, size=(n_boot, K)) / (B - 1)
    else:
        u = np.broadcast_to(sigma_hat + omega_hat, (n_boot, K)).copy()

    v_star = np.maximum(np.maximum(u - om, 0.0) + om / max(R, 1), VAR_FLOOR)
    y_star = rng.normal(0.0, np.sqrt(v_true), size=(n_boot, K))   # mu drops out
    return _weighted_Q(y_star, v_star)


def calibrated_q_test(y, sigma_hat, omega_hat, R, B,
                      n_boot=DEFAULT_NBOOT, rng=None):
    """
    Calibrated heterogeneity test for one feature.

    Returns (Q_obs, p_calibrated, p_chi2). The chi^2 p-value is returned
    alongside so that every table can show the uncorrected and the calibrated
    number side by side.
    """
    from scipy import stats

    y = np.asarray(y, dtype=float)
    sigma_hat = np.asarray(sigma_hat, dtype=float)
    omega_hat = np.asarray(omega_hat, dtype=float)
    K = y.size
    v_hat = np.maximum(sigma_hat + omega_hat / max(R, 1), VAR_FLOOR)

    Q_obs = float(_weighted_Q(y, v_hat))
    p_chi2 = float(stats.chi2.sf(Q_obs, K - 1))

    Qnull = simulate_null_Q(sigma_hat, omega_hat, R, B, n_boot=n_boot, rng=rng)
    # (1 + #{Q* >= Q_obs}) / (n_boot + 1): never returns an exact zero, which
    # matters because the uncalibrated pipeline reported p_adj = 7.9e-18.
    p_cal = float((1.0 + np.sum(Qnull >= Q_obs)) / (n_boot + 1.0))
    return Q_obs, p_cal, p_chi2


def calibrated_flags(Y, Sigma, Omega, R, B, alpha=0.05,
                     n_boot=DEFAULT_NBOOT, seed=0):
    """
    Run the calibrated test for every feature of an audit and apply BH.

    Parameters
    ----------
    Y      : (K, d) client mean attributions
    Sigma  : (K, d) client finite-sample variance components
    Omega  : (K, d) client explainer Monte-Carlo variance components

    Returns a dict of arrays, each of length d:
        Q, p_cal, p_chi2, p_adj_cal, p_adj_chi2, flag_cal, flag_chi2
    """
    Y = np.asarray(Y, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    Omega = np.asarray(Omega, dtype=float)
    d = Y.shape[1]
    rng = np.random.default_rng(seed)

    Q = np.zeros(d); p_cal = np.zeros(d); p_chi2 = np.zeros(d)
    for j in range(d):
        Q[j], p_cal[j], p_chi2[j] = calibrated_q_test(
            Y[:, j], Sigma[:, j], Omega[:, j], R, B, n_boot=n_boot, rng=rng)

    adj_cal = benjamini_hochberg(p_cal)
    adj_chi2 = benjamini_hochberg(p_chi2)
    return dict(Q=Q, p_cal=p_cal, p_chi2=p_chi2,
                p_adj_cal=adj_cal, p_adj_chi2=adj_chi2,
                flag_cal=adj_cal <= alpha, flag_chi2=adj_chi2 <= alpha)


def resolution_floor(n_boot=DEFAULT_NBOOT):
    """Smallest p-value the bootstrap can report: 1/(n_boot+1)."""
    return 1.0 / (n_boot + 1.0)
