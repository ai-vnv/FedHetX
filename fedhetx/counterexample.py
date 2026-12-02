"""
The d = 2, K = 2 counterexample of the supplement, solved and certified.

Claim under test.  With
    Sigma_1 = [[1, 0.99], [0.99, 1]],  Sigma_2 = [[1.01, -0.99], [-0.99, 1.01]]
the per-feature outer bound gives tau^2_1 <= min_k (Sigma_k)_11 = 1.00, but the
largest T'_11 consistent with the *matrix* constraints
    T' >= 0,  Sigma_1 - T' >= 0,  Sigma_2 - T' >= 0
is far smaller.

The obvious mechanism ("pushing T'_11 higher forces (Sigma_1 - T')_11 -> 0")
is false at the optimum, so the maximum needs a proof. This script

  (a) solves the primal to high accuracy,
  (b) reports which constraints are active and in which directions,
  (c) computes a DUAL certificate, so the maximum is certified rather than
      asserted:

      primal   max <E11, X>   s.t.  X >= 0,  Sigma_k - X >= 0  (k = 1, 2)
      dual     min <Y1, Sigma_1> + <Y2, Sigma_2>
               s.t.  Y1, Y2 >= 0,   Y1 + Y2 - E11 >= 0

      Slater holds (X = eps*I is strictly feasible for small eps > 0, since both
      Sigma_k are positive definite), so the optimal values coincide and any
      dual-feasible (Y1, Y2) upper-bounds the primal optimum.

Output: results/counterexample.json
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.optimize import minimize

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

S1 = np.array([[1.00, 0.99], [0.99, 1.00]])
S2 = np.array([[1.01, -0.99], [-0.99, 1.01]])
E11 = np.array([[1.0, 0.0], [0.0, 0.0]])


def sym(v):
    """(a, b, c) -> [[a, b], [b, c]]"""
    return np.array([[v[0], v[1]], [v[1], v[2]]])


def lmin(M):
    return float(np.linalg.eigvalsh(M)[0])


# --------------------------------------------------------------------------- #
#  primal
# --------------------------------------------------------------------------- #
def solve_primal():
    cons = [
        {"type": "ineq", "fun": lambda v: lmin(sym(v))},
        {"type": "ineq", "fun": lambda v: lmin(S1 - sym(v))},
        {"type": "ineq", "fun": lambda v: lmin(S2 - sym(v))},
    ]
    best = None
    rng = np.random.default_rng(0)
    for _ in range(60):
        x0 = np.array([rng.uniform(0, 0.05), rng.uniform(-0.05, 0.05),
                       rng.uniform(0, 0.05)])
        r = minimize(lambda v: -v[0], x0, constraints=cons, method="SLSQP",
                     options=dict(maxiter=800, ftol=1e-14))
        if r.success and all(c["fun"](r.x) >= -1e-10 for c in cons):
            if best is None or r.x[0] > best.x[0]:
                best = r
    return best


# --------------------------------------------------------------------------- #
#  dual certificate
# --------------------------------------------------------------------------- #
def solve_dual():
    """min <Y1,S1> + <Y2,S2> s.t. Y1, Y2 >= 0, Y1 + Y2 - E11 >= 0."""
    cons = [
        {"type": "ineq", "fun": lambda v: lmin(sym(v[:3]))},
        {"type": "ineq", "fun": lambda v: lmin(sym(v[3:]))},
        {"type": "ineq", "fun": lambda v: lmin(sym(v[:3]) + sym(v[3:]) - E11)},
    ]

    def obj(v):
        return float(np.sum(sym(v[:3]) * S1) + np.sum(sym(v[3:]) * S2))

    best = None
    rng = np.random.default_rng(1)
    for _ in range(200):
        x0 = np.concatenate([[rng.uniform(0.3, 0.7), rng.uniform(-.5, .5),
                              rng.uniform(0, 1.0)],
                             [rng.uniform(0.3, 0.7), rng.uniform(-.5, .5),
                              rng.uniform(0, 1.0)]])
        r = minimize(obj, x0, constraints=cons, method="SLSQP",
                     options=dict(maxiter=2000, ftol=1e-14))
        if r.success and all(c["fun"](r.x) >= -1e-9 for c in cons):
            if best is None or obj(r.x) < obj(best.x):
                best = r
    return best


def main():
    p = solve_primal()
    T = sym(p.x)
    d = solve_dual()
    Y1, Y2 = sym(d.x[:3]), sym(d.x[3:])
    dual_val = float(np.sum(Y1 * S1) + np.sum(Y2 * S2))

    slack1, slack2 = S1 - T, S2 - T
    out = dict(
        Sigma1=S1.tolist(), Sigma2=S2.tolist(),
        outer_bound=float(min(S1[0, 0], S2[0, 0])),
        primal_value=float(T[0, 0]),
        T_star=T.tolist(),
        dual_value=dual_val,
        duality_gap=float(dual_val - T[0, 0]),
        Y1=Y1.tolist(), Y2=Y2.tolist(),
        dual_feasibility=dict(
            lmin_Y1=lmin(Y1), lmin_Y2=lmin(Y2),
            lmin_Y1_plus_Y2_minus_E11=lmin(Y1 + Y2 - E11)),
        eig=dict(
            T=np.linalg.eigvalsh(T).tolist(),
            Sigma1_minus_T=np.linalg.eigvalsh(slack1).tolist(),
            Sigma2_minus_T=np.linalg.eigvalsh(slack2).tolist(),
            Sigma1=np.linalg.eigvalsh(S1).tolist(),
            Sigma2=np.linalg.eigvalsh(S2).tolist()),
        diagonal_of_slack=dict(
            Sigma1_minus_T_11=float(slack1[0, 0]),
            Sigma2_minus_T_11=float(slack2[0, 0])),
        null_directions=dict(
            T=np.linalg.eigh(T)[1][:, 0].tolist(),
            Sigma1_minus_T=np.linalg.eigh(slack1)[1][:, 0].tolist(),
            Sigma2_minus_T=np.linalg.eigh(slack2)[1][:, 0].tolist(),
            Sigma1=np.linalg.eigh(S1)[1][:, 0].tolist(),
            Sigma2=np.linalg.eigh(S2)[1][:, 0].tolist()),
        ratio_outer_to_exact=float(min(S1[0, 0], S2[0, 0]) / T[0, 0]),
    )
    json.dump(out, open(os.path.join(RES, "counterexample.json"), "w"), indent=2)

    print("outer bound  min_k (Sigma_k)_11 =", out["outer_bound"])
    print("primal  max T'_11               = %.6f" % out["primal_value"])
    print("dual    upper bound             = %.6f" % out["dual_value"])
    print("duality gap                     = %.2e" % out["duality_gap"])
    print("outer bound / exact             = %.1fx" % out["ratio_outer_to_exact"])
    print("T* =\n", np.round(T, 6))
    print("eigenvalues  T*            :", np.round(out["eig"]["T"], 6))
    print("eigenvalues  Sigma1 - T*   :", np.round(out["eig"]["Sigma1_minus_T"], 6))
    print("eigenvalues  Sigma2 - T*   :", np.round(out["eig"]["Sigma2_minus_T"], 6))
    print("(Sigma1 - T*)_11           : %.6f   <- NOT driven to zero"
          % out["diagonal_of_slack"]["Sigma1_minus_T_11"])
    print("null direction of T*       :", np.round(out["null_directions"]["T"], 4))
    print("null direction Sigma1 - T* :",
          np.round(out["null_directions"]["Sigma1_minus_T"], 4))
    print("null direction Sigma2 - T* :",
          np.round(out["null_directions"]["Sigma2_minus_T"], 4))


if __name__ == "__main__":
    main()
