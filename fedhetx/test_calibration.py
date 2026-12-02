"""
Correctness tests for the calibrated heterogeneity null.

Each test pins a property that must hold for the calibration to mean anything,
and each is checkable without trusting the implementation:

  * BH adjusted p-values match an independent computation and stay monotone.
  * The bootstrap null reduces to chi^2_{K-1} when there is nothing to
    calibrate, i.e. when the reported variances carry no estimation error
    (R, B -> infinity is approximated by a very large B and R).
  * The calibrated p-value is *larger* than the chi^2 p-value in the regime the
    paper cares about (small B, so noisy v_hat) -- that is the whole point.
  * The calibrated test has approximately its nominal size under a true null,
    where chi^2 does not.
  * The reported p-value can never be zero, so no result can claim a precision
    the bootstrap does not have.

Run:
    pytest fedhetx/test_calibration.py
    python fedhetx/test_calibration.py       # no pytest needed
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibration import (benjamini_hochberg, calibrated_q_test,   # noqa: E402
                         resolution_floor, simulate_null_Q)


def test_bh_matches_independent_computation():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.9])
    m = p.size
    order = np.argsort(p)
    raw = p[order] * m / np.arange(1, m + 1)
    expected = np.empty(m)
    expected[order] = np.minimum.accumulate(raw[::-1])[::-1]
    got = benjamini_hochberg(p)
    assert np.allclose(got, np.clip(expected, 0, 1), rtol=1e-12)
    # monotone in the original p-values
    assert np.all(np.diff(got[np.argsort(p)]) >= -1e-12)


def test_null_reduces_to_chi2_when_variances_are_known():
    """With R, B huge the plug-in noise vanishes and Q* must look chi^2_{K-1}."""
    K = 12
    rng = np.random.default_rng(0)
    sigma = np.full(K, 0.02)
    omega = np.full(K, 0.01)
    Q = simulate_null_Q(sigma, omega, R=4000, B=8000, n_boot=40000, rng=rng)
    # compare the mean and the 95th percentile against chi^2_{K-1}
    assert abs(Q.mean() - (K - 1)) < 0.15 * (K - 1), Q.mean()
    q95 = np.quantile(Q, 0.95)
    assert abs(q95 - stats.chi2.ppf(0.95, K - 1)) < 0.15 * stats.chi2.ppf(0.95, K - 1)


def test_calibrated_p_exceeds_chi2_p_when_v_is_noisy():
    """Small B makes v_hat noisy; the calibrated reference must be less eager."""
    rng = np.random.default_rng(1)
    K = 20
    y = rng.normal(0.0, np.sqrt(0.03), size=K)
    sigma = np.full(K, 0.02)
    omega = np.full(K, 0.01)
    _, p_cal, p_chi2 = calibrated_q_test(y, sigma, omega, R=3, B=6,
                                         n_boot=20000, rng=rng)
    assert p_cal >= p_chi2, (p_cal, p_chi2)


def test_calibrated_size_is_near_nominal_where_chi2_is_not():
    """The property the paper claims: nominal-ish size under a true null."""
    rng = np.random.default_rng(2)
    K, R, B, reps = 20, 3, 6, 300
    rej_chi2 = rej_cal = 0
    for _ in range(reps):
        # true within-client variances, then the client's noisy estimates
        v_samp = 0.02 * np.exp(rng.uniform(-0.5, 0.5, size=K))
        v_expl = np.full(K, 0.01)
        y = rng.normal(0.0, np.sqrt(v_samp + v_expl / R))          # tau^2 = 0
        om = v_expl * rng.chisquare(R - 1, size=K) / (R - 1)
        u = (v_samp + v_expl) * rng.chisquare(B - 1, size=K) / (B - 1)
        sg = np.maximum(u - om, 0.0)
        _, p_cal, p_chi2 = calibrated_q_test(y, sg, om, R, B, n_boot=2000,
                                             rng=rng)
        rej_chi2 += p_chi2 <= 0.05
        rej_cal += p_cal <= 0.05
    size_chi2 = rej_chi2 / reps
    size_cal = rej_cal / reps
    # chi^2 must be clearly broken, and the calibrated test clearly better
    assert size_chi2 > 0.12, size_chi2
    assert size_cal < 0.12, size_cal
    assert size_cal < size_chi2


def test_p_value_never_zero():
    rng = np.random.default_rng(3)
    K = 10
    y = np.arange(K, dtype=float) * 10.0            # absurdly heterogeneous
    sigma = np.full(K, 1e-4)
    omega = np.full(K, 1e-4)
    _, p_cal, p_chi2 = calibrated_q_test(y, sigma, omega, R=3, B=6,
                                         n_boot=1000, rng=rng)
    assert p_chi2 == 0.0 or p_chi2 < 1e-300        # chi^2 underflows
    assert p_cal >= resolution_floor(1000) - 1e-15
    assert p_cal > 0.0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print("PASS ", fn.__name__)
        except AssertionError as exc:
            failed += 1
            print("FAIL ", fn.__name__, "--", exc)
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
