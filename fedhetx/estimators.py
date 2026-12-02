"""
Random-effects heterogeneity estimators for the FedHetX paper.

Univariate (per-feature) estimators of the between-client variance tau^2 from
per-client point estimates y_k and their (estimated) within-client variances v_k:

    y_k ~ N(mu, tau^2 + v_k),   v_k known/estimated.

Implemented:
    - DerSimonian-Laird (DL) moment estimator          [dersimonian1986meta]
    - Paule-Mandel (PM) iterative estimator            [paule1982consensus]
    - REML (restricted maximum likelihood)             [viechtbauer2005bias]
    - Cochran's Q + heterogeneity test p-value         [cochran1954combination]
    - Knapp-Hartung (KH) adjusted CI for mu            [knapp2003improved]
    - Q-profile CI for tau^2                           [viechtbauer2007confidence]
    - REML profile-likelihood CI for tau^2

All textbook; each returns transparent, checkable quantities. No modelling
decisions live here -- this file consumes (y_k, v_k) and returns estimates.
"""
from __future__ import annotations
import numpy as np
from scipy import stats, optimize

Z975 = stats.norm.ppf(0.975)


def _weighted_mean(y, w):
    return np.sum(w * y) / np.sum(w)


def _check(y, v):
    """
    Validate (y, v) before any estimator touches them.

    Without this, a zero/negative variance silently produces inf weights and the
    estimators return nan rather than failing. Callers clamp v in practice, but
    the library should not depend on the caller being careful.
    """
    y = np.asarray(y, dtype=float)
    v = np.asarray(v, dtype=float)
    if y.ndim != 1 or v.ndim != 1 or y.shape != v.shape:
        raise ValueError("y and v must be 1-D arrays of equal length; got "
                         f"{y.shape} and {v.shape}")
    if y.size < 2:
        raise ValueError(f"need at least 2 units to estimate heterogeneity; got {y.size}")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(v)):
        raise ValueError("y and v must be finite")
    if np.any(v <= 0):
        raise ValueError("within-unit variances v must be strictly positive")
    return y, v


def cochran_Q(y, v):
    y, v = _check(y, v)
    w = 1.0 / v
    mu = _weighted_mean(y, w)
    Q = float(np.sum(w * (y - mu) ** 2))
    df = y.size - 1
    p = float(stats.chi2.sf(Q, df)) if df > 0 else np.nan
    return Q, df, p


def dl_tau2(y, v):
    """DerSimonian-Laird moment estimator of tau^2 (truncated at 0)."""
    y, v = _check(y, v)
    w = 1.0 / v
    Q, df, _ = cochran_Q(y, v)
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    return max(0.0, (Q - df) / C) if C > 0 else 0.0


def pm_tau2(y, v, tol=1e-8, max_iter=200):
    """Paule-Mandel: solve sum w_k(tau2)(y_k-mu)^2 = K-1."""
    y, v = _check(y, v)
    k = y.size
    df = k - 1

    def gen_Q(t2):
        w = 1.0 / (v + t2)
        mu = _weighted_mean(y, w)
        return np.sum(w * (y - mu) ** 2)

    if gen_Q(0.0) <= df:          # no heterogeneity detectable
        return 0.0
    lo, hi = 0.0, 1.0
    while gen_Q(hi) > df:         # bracket the root
        hi *= 2.0
        if hi > 1e12:
            return hi
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if gen_Q(mid) > df:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def _reml_negll(t2, y, v):
    w = 1.0 / (v + t2)
    mu = _weighted_mean(y, w)
    # restricted log-likelihood (up to constants)
    ll = -0.5 * np.sum(np.log(v + t2)) \
         - 0.5 * np.sum(w * (y - mu) ** 2) \
         - 0.5 * np.log(np.sum(w))
    return -ll


def reml_tau2(y, v):
    """REML estimator of tau^2 via bounded 1-D optimisation of the restricted LL."""
    y, v = _check(y, v)
    hi = max(1e-6, 10.0 * np.var(y))
    res = optimize.minimize_scalar(_reml_negll, bounds=(0.0, hi),
                                   args=(y, v), method="bounded")
    return max(0.0, float(res.x))


def reml_at_boundary(y, v):
    """True when the REML optimum is tau^2 = 0.

    Bounded Brent never returns exactly 0, so a threshold on reml_tau2 cannot
    detect the boundary. Test the one-sided slope of the restricted log-lik at 0.
    """
    y, v = _check(y, v)
    h = 1e-6 * float(np.mean(v))
    return _reml_negll(h, y, v) >= _reml_negll(0.0, y, v)


def pooled_mean(y, v, tau2):
    w = 1.0 / (v + tau2)
    mu = _weighted_mean(y, w)
    se = np.sqrt(1.0 / np.sum(w))
    return mu, se, w


def knapp_hartung_ci(y, v, tau2, alpha=0.05):
    """KH-adjusted CI for mu using a t_{K-1} reference and a scale factor q."""
    k = y.size
    w = 1.0 / (v + tau2)
    mu = _weighted_mean(y, w)
    q = np.sum(w * (y - mu) ** 2) / (k - 1)     # KH scale
    se_kh = np.sqrt(q / np.sum(w))
    tcrit = stats.t.ppf(1 - alpha / 2, k - 1)
    return mu, (mu - tcrit * se_kh, mu + tcrit * se_kh)


def wald_mu_ci(y, v, tau2, alpha=0.05):
    mu, se, _ = pooled_mean(y, v, tau2)
    z = stats.norm.ppf(1 - alpha / 2)
    return mu, (mu - z * se, mu + z * se)


def dl_wald_tau2_ci(y, v, tau2_dl, alpha=0.05):
    """
    Wald-type CI for tau^2 around the DL estimate. This is the naive interval
    commonly used in practice; it is known to be poor at small K (it can even
    dip below 0 and is truncated). Included to contrast with Q-profile/REML.
    """
    w = 1.0 / v
    k = y.size
    s1, s2, s3 = np.sum(w), np.sum(w ** 2), np.sum(w ** 3)
    C = s1 - s2 / s1
    # variance of the DL estimator (Biggerstaff & Tweedie approximation)
    mu = _weighted_mean(y, w)
    Q = np.sum(w * (y - mu) ** 2)
    var_tau2 = (2.0 / C ** 2) * (
        (k - 1) + 2.0 * (s2 - s3 / s1) * tau2_dl + 0.5 * (s2 - s3 / s1) ** 2 * tau2_dl ** 2 / (k - 1 + 1e-12)
    )
    se = np.sqrt(max(var_tau2, 0.0))
    z = stats.norm.ppf(1 - alpha / 2)
    return (max(0.0, tau2_dl - z * se), tau2_dl + z * se)


def qprofile_tau2_ci(y, v, alpha=0.05):
    """Q-profile CI for tau^2 (Viechtbauer 2007): invert the generalised Q stat."""
    k = y.size
    df = k - 1

    def gen_Q(t2):
        w = 1.0 / (v + t2)
        mu = _weighted_mean(y, w)
        return np.sum(w * (y - mu) ** 2)

    lo_q = stats.chi2.ppf(alpha / 2, df)
    hi_q = stats.chi2.ppf(1 - alpha / 2, df)

    def solve(target):
        if gen_Q(0.0) <= target:
            return 0.0
        lo, hi = 0.0, 1.0
        while gen_Q(hi) > target:
            hi *= 2.0
            if hi > 1e12:
                return hi
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if gen_Q(mid) > target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # upper Q bound -> lower tau2; lower Q bound -> upper tau2
    tau2_lower = solve(hi_q)
    tau2_upper = solve(lo_q)
    return (tau2_lower, tau2_upper)


def reml_profile_tau2_ci(y, v, alpha=0.05):
    """Profile-likelihood CI for tau^2 from the REML restricted likelihood."""
    t2_hat = reml_tau2(y, v)
    ll_hat = -_reml_negll(t2_hat, y, v)
    crit = 0.5 * stats.chi2.ppf(1 - alpha, 1)

    def g(t2):
        return (ll_hat - (-_reml_negll(t2, y, v))) - crit

    # lower bound in [0, t2_hat]
    lower = 0.0
    if g(0.0) > 0:      # even tau2=0 is outside -> CI lower is 0
        lower = 0.0
    else:
        try:
            lower = optimize.brentq(g, 0.0, t2_hat) if t2_hat > 0 else 0.0
        except ValueError:
            lower = 0.0
    # upper bound in [t2_hat, big]
    hi = max(t2_hat * 4 + 1e-3, 10 * np.var(y) + 1e-3)
    while g(hi) > 0 and hi < 1e12:
        hi *= 2
    try:
        upper = optimize.brentq(g, t2_hat, hi)
    except ValueError:
        upper = hi
    return (lower, upper)


def cochran_q(y, v):
    """Convenience wrapper returning just (Q, p) from Cochran's heterogeneity test.

    Thin alias over :func:`cochran_Q` (which also returns the degrees of freedom)
    for callers that only want the statistic and its p-value.
    """
    Q, _df, p = cochran_Q(y, v)
    return Q, p


def compute_reml_i2(y, v):
    """One-call REML variance decomposition for a single feature.

    Given per-client point attributions ``y`` and their (estimated) within-client
    variances ``v``, returns the REML between-client heterogeneity ``tau2``, the
    typical within-client variance ``v_typ = mean(v)``, and the signal fraction
    ``I2 = tau2 / (tau2 + v_typ)`` used throughout the paper.
    """
    y, v = _check(y, v)
    tau2 = reml_tau2(y, v)
    v_typ = float(np.mean(v))
    denom = tau2 + v_typ
    i2 = float(tau2 / denom) if denom > 0 else 0.0
    return tau2, v_typ, i2


ESTIMATORS = {
    "DL": dl_tau2,
    "PM": pm_tau2,
    "REML": reml_tau2,
}
