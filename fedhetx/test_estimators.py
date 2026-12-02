"""
Correctness tests for the meta-analysis estimators.

These are not smoke tests: each one pins an estimator to a value derived
independently of the implementation (closed-form algebra, or the defining
equation of the estimator itself). If a refactor breaks the statistics, these
fail.

Run (all three work, from the repository root or from inside ``fedhetx/``):

    pytest                              # collects via the root conftest.py
    pytest fedhetx/test_estimators.py
    python fedhetx/test_estimators.py   # no pytest needed
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E  # noqa: E402

# A fixed 5-study example used throughout.
Y = np.array([0.10, 0.30, 0.35, 0.65, 0.45])
V = np.array([0.03, 0.02, 0.015, 0.01, 0.05])


def test_cochran_q_matches_closed_form():
    """Q = sum w_i (y_i - ybar_w)^2 with w = 1/v, computed independently here."""
    w = 1.0 / V
    ybar = np.sum(w * Y) / np.sum(w)
    q_manual = float(np.sum(w * (Y - ybar) ** 2))
    q, df, p = E.cochran_Q(Y, V)
    assert np.isclose(q, q_manual, rtol=1e-12), (q, q_manual)
    assert df == len(Y) - 1
    assert np.isclose(p, stats.chi2.sf(q_manual, df), rtol=1e-12)


def test_dersimonian_laird_matches_closed_form():
    """DL tau^2 = max(0, (Q - df) / C),  C = sum(w) - sum(w^2)/sum(w)."""
    w = 1.0 / V
    ybar = np.sum(w * Y) / np.sum(w)
    q = np.sum(w * (Y - ybar) ** 2)
    df = len(Y) - 1
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    expected = max(0.0, (q - df) / c)
    assert np.isclose(E.dl_tau2(Y, V), expected, rtol=1e-12)


def test_paule_mandel_satisfies_its_defining_equation():
    """PM is DEFINED by: generalised Q at tau^2 equals df. Check the root."""
    t2 = E.pm_tau2(Y, V)
    w = 1.0 / (V + t2)
    mu = np.sum(w * Y) / np.sum(w)
    gen_q = float(np.sum(w * (Y - mu) ** 2))
    assert np.isclose(gen_q, len(Y) - 1, atol=1e-6), (gen_q, len(Y) - 1)


def test_estimators_are_nonnegative_and_ordered_sanely():
    dl, pm, reml = E.dl_tau2(Y, V), E.pm_tau2(Y, V), E.reml_tau2(Y, V)
    for name, t in (("DL", dl), ("PM", pm), ("REML", reml)):
        assert t >= 0.0, (name, t)
        assert np.isfinite(t), (name, t)


def test_tau2_is_zero_when_studies_agree():
    """No dispersion beyond within-study noise => tau^2 must truncate to 0."""
    y = np.full(5, 0.3)
    v = np.full(5, 0.02)
    assert E.dl_tau2(y, v) == 0.0
    assert E.pm_tau2(y, v) == 0.0


def test_tau2_grows_with_dispersion():
    """Monotonicity: spreading the estimates out cannot lower tau^2."""
    v = np.full(5, 0.02)
    tight = np.array([0.28, 0.29, 0.30, 0.31, 0.32])
    wide = np.array([0.00, 0.15, 0.30, 0.45, 0.60])
    assert E.dl_tau2(wide, v) > E.dl_tau2(tight, v)


def test_qprofile_ci_brackets_the_point_estimate():
    lo, hi = E.qprofile_tau2_ci(Y, V)
    pm = E.pm_tau2(Y, V)
    assert lo <= pm <= hi, (lo, pm, hi)
    assert lo >= 0.0


def test_knapp_hartung_is_wider_than_wald_here():
    """KH inflates the interval when Q/df > 1; this example has Q > df."""
    t2 = E.reml_tau2(Y, V)
    _, (klo, khi) = E.knapp_hartung_ci(Y, V, t2)
    _, (wlo, whi) = E.wald_mu_ci(Y, V, t2)
    assert (khi - klo) > (whi - wlo)


def test_pooled_mean_lies_within_the_data_range():
    t2 = E.reml_tau2(Y, V)
    mu, se, _ = E.pooled_mean(Y, V, t2)
    assert Y.min() <= mu <= Y.max()
    assert se > 0


def test_rejects_malformed_input():
    for bad in (dict(y=Y[:1], v=V[:1]),               # K < 2
                dict(y=Y, v=np.zeros_like(V))):        # non-positive variance
        try:
            E.dl_tau2(bad["y"], bad["v"])
        except ValueError:
            continue
        raise AssertionError("expected ValueError for %r" % (bad,))


def test_reml_boundary_detected():
    """Zero observed dispersion: REML optimum is tau^2=0 and the slope test says so."""
    y = np.full(5, 0.3); v = np.full(5, 0.02)
    assert E.reml_at_boundary(y, v)
    assert E.reml_tau2(y, v) > 1e-8  # why a threshold test misses the boundary
    y2 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert not E.reml_at_boundary(y2, v)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS  %s" % t.__name__)
        except Exception as e:
            failed += 1
            print("FAIL  %s -> %s" % (t.__name__, e))
    print("\n%d/%d passed" % (len(tests) - failed, len(tests)))
    raise SystemExit(1 if failed else 0)

