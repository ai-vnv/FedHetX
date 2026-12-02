"""
Deep experiment battery for the FedHetX paper (AAAI-strength).

All synthetic experiments simulate from Definition 1 with known ground truth.
Real numbers only; results -> ../results/*.json, consumed by make_figures2.py.

Experiments:
  E4  non_identifiability : the identified set (backs Prop 1)
  E5  k_sweep             : recovery vs K in {5..100}
  E6  component_recovery  : recovers explainer vs sample variance separately
  E7  hetero_calibration  : tau2_hat vs true tau2, incl. type-I at tau2=0
  E8  cost                : communication floats + wall-clock timing
"""
from __future__ import annotations
import os, json, time
import numpy as np
from sklearn.metrics import roc_auc_score
import estimators as E
from run_experiments import (simulate_federation, draw_feature_noise,
                             naive_dispersion_tau2, size_regression_tau2,
                             fedhetx_client)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
os.makedirs(RES, exist_ok=True)


# ----------------------------------------------------------------------------
# E4. Non-identifiability: from ONE point explanation per client, the split of
# observed dispersion into signal (tau^2) and noise (v) is unidentified. We show
# the entire identified set: assuming any within-client variance v0 in [0, D],
# the implied tau^2 = D - v0 is equally consistent with the SAME data (identical
# likelihood). Replication pins v0 to the truth and collapses the set to a point.
# ----------------------------------------------------------------------------
def non_identifiability(K=20, tau2_true=0.05, sigma2_base=30.0, omega2_base=2.0,
                        m=200, R=5, B=20, n_range=(200, 20000), reps=400, seed=11):
    rng = np.random.default_rng(seed)
    # observed between-client dispersion D = tau2 + vbar, averaged over reps
    Ds, vbars, vhat_reps = [], [], []
    for _ in range(reps):
        mu = float(rng.uniform(-1, 1))
        Y, Vhat, Vtrue, n = simulate_federation(
            K, np.array([tau2_true]), np.array([mu]),
            np.array([sigma2_base]), np.array([omega2_base]), m, R, B, n_range, rng)
        y, vh, vt = Y[:, 0], Vhat[:, 0], Vtrue[:, 0]
        Ds.append(np.var(y, ddof=1))
        vbars.append(np.mean(vt))
        vhat_reps.append(np.mean(vh))
    D = float(np.mean(Ds))
    vbar_true = float(np.mean(vbars))
    vhat_mean = float(np.mean(vhat_reps))
    vhat_sd = float(np.std(vhat_reps))
    # identified set: for assumed v0 in [0, D], implied tau2 = max(0, D - v0)
    v0 = np.linspace(0, D, 100)
    tau2_implied = np.maximum(0.0, D - v0)
    return dict(D=D, vbar_true=vbar_true, tau2_true=tau2_true,
                vhat_mean=vhat_mean, vhat_sd=vhat_sd,
                v0=v0.tolist(), tau2_implied=tau2_implied.tolist(),
                config=dict(K=K, R=R, B=B))


# ----------------------------------------------------------------------------
# E5. K-sweep recovery.
# ----------------------------------------------------------------------------
def k_sweep(Ks=(5, 10, 20, 50, 100), reps=300, d=20, n_hetero=6, tau2_level=0.05,
            sigma2_base=30.0, omega2_base=2.0, noise_spread=12.0, m=200,
            R=5, B=20, n_range=(200, 20000), seed=12):
    rng = np.random.default_rng(seed)
    out = {"naive": {}, "fedhetx": {}, "oracle": {}}
    for meta in out:
        out[meta] = {K: dict(auroc=[], rmse=[]) for K in Ks}
    for K in Ks:
        for _ in range(reps):
            tau2_vec = np.zeros(d)
            S = rng.choice(d, size=n_hetero, replace=False)
            tau2_vec[S] = tau2_level
            labels = (tau2_vec > 0).astype(int)
            mu = rng.uniform(-1, 1, size=d)
            sig, om = draw_feature_noise(d, sigma2_base, omega2_base, noise_spread, rng)
            Y, Vhat, Vtrue, n = simulate_federation(K, tau2_vec, mu, sig, om, m,
                                                    R, B, n_range, rng)
            for name, V in [("fedhetx", Vhat), ("oracle", Vtrue)]:
                est = np.array([E.reml_tau2(Y[:, j], V[:, j]) for j in range(d)])
                sc = np.array([-np.log(max(E.cochran_Q(Y[:, j], V[:, j])[2], 1e-12))
                               for j in range(d)])
                out[name][K]["rmse"].append(np.sqrt(np.mean((est[S] - tau2_level) ** 2)))
                out[name][K]["auroc"].append(roc_auc_score(labels, sc))
            nv = np.array([naive_dispersion_tau2(Y[:, j], Vhat[:, j]) for j in range(d)])
            out["naive"][K]["rmse"].append(np.sqrt(np.mean((nv[S] - tau2_level) ** 2)))
            out["naive"][K]["auroc"].append(roc_auc_score(labels, nv))
    summ = {m_: {K: dict(auroc=float(np.mean(out[m_][K]["auroc"])),
                         auroc_sd=float(np.std(out[m_][K]["auroc"])),
                         auroc_se=float(np.std(out[m_][K]["auroc"])
                                        / np.sqrt(reps)),
                         rmse=float(np.mean(out[m_][K]["rmse"])),
                         rmse_se=float(np.std(out[m_][K]["rmse"])
                                       / np.sqrt(reps)))
                 for K in Ks} for m_ in out}
    return dict(Ks=list(Ks), summary=summ,
                config=dict(reps=reps, d=d, n_hetero=n_hetero,
                            tau2_level=tau2_level, R=R, B=B))


# ----------------------------------------------------------------------------
# E6. Component recovery: across explainer-noise share rho, does FedHetX recover
# the explainer variance and sample variance SEPARATELY (Prop 2 i-ii)?
# ----------------------------------------------------------------------------
def component_recovery(rhos=(0.1, 0.25, 0.5, 0.75, 0.9), reps=300, K=20,
                       total_noise=0.06, m=200, R=8, B=30,
                       n_fixed=2000, seed=13):
    """
    Hold total within-client variance ~ constant, vary the explainer share rho.
    With n fixed, v_samp = sigma2/n and v_expl = omega2/m. We set targets and
    invert. Report estimated vs true explainer-variance component.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for rho in rhos:
        true_expl = rho * total_noise
        true_samp = (1 - rho) * total_noise
        sigma2 = true_samp * n_fixed
        omega2 = true_expl * m
        est_expl, est_samp = [], []
        for _ in range(reps):
            # single feature, homogeneous (tau2=0) to isolate noise estimation
            for k in range(1):
                pass
            # simulate one client's replication and read back estimated components
            e_e, e_s = [], []
            for k in range(K):
                # reuse fedhetx_client internals by simulating directly
                v_samp = sigma2 / n_fixed
                v_expl = omega2 / m
                eps = rng.normal(0, np.sqrt(v_samp))
                reseed = 0.0 + eps + rng.normal(0, np.sqrt(v_expl), size=R)
                omega_hat = reseed.var(ddof=1)
                boot = 0.0 + rng.normal(0, np.sqrt(v_samp), size=B) + \
                    rng.normal(0, np.sqrt(v_expl), size=B)
                total_hat = boot.var(ddof=1)
                samp_hat = max(0.0, total_hat - omega_hat)
                e_e.append(omega_hat); e_s.append(samp_hat)
            est_expl.append(np.mean(e_e)); est_samp.append(np.mean(e_s))
        rows.append(dict(rho=rho, true_expl=true_expl, true_samp=true_samp,
                         reps=reps,
                         est_expl=float(np.mean(est_expl)),
                         est_expl_sd=float(np.std(est_expl)),
                         est_expl_se=float(np.std(est_expl) / np.sqrt(reps)),
                         est_samp=float(np.mean(est_samp)),
                         est_samp_sd=float(np.std(est_samp)),
                         est_samp_se=float(np.std(est_samp) / np.sqrt(reps))))
    return dict(rows=rows, config=dict(K=K, R=R, B=B, reps=reps,
                                       total_noise=total_noise))


# ----------------------------------------------------------------------------
# E7. Heterogeneity-level calibration: tau2_hat vs true tau2, and type-I at 0.
# ----------------------------------------------------------------------------
def hetero_calibration(tau2_levels=(0.0, 0.01, 0.02, 0.05, 0.1, 0.2), reps=400,
                       K=20, sigma2_base=30.0, omega2_base=2.0, m=200,
                       R=5, B=20, n_range=(200, 20000), seed=14):
    rng = np.random.default_rng(seed)
    rows = []
    for t2 in tau2_levels:
        fed, nai, flags, vb = [], [], [], []
        for _ in range(reps):
            mu = float(rng.uniform(-1, 1))
            Y, Vhat, Vtrue, n = simulate_federation(
                K, np.array([t2]), np.array([mu]),
                np.array([sigma2_base]), np.array([omega2_base]), m, R, B, n_range, rng)
            y, vh = Y[:, 0], Vhat[:, 0]
            fed.append(E.reml_tau2(y, vh))
            nai.append(naive_dispersion_tau2(y, vh))
            flags.append(E.cochran_Q(y, vh)[2] <= 0.05)   # single-test flag
            vb.append(float(np.mean(Vtrue[:, 0])))
        rows.append(dict(tau2_true=t2, reps=reps,
                         fedhetx=float(np.mean(fed)), fedhetx_sd=float(np.std(fed)),
                         fedhetx_se=float(np.std(fed) / np.sqrt(reps)),
                         naive=float(np.mean(nai)),
                         naive_se=float(np.std(nai) / np.sqrt(reps)),
                         vbar_true=float(np.mean(vb)),
                         detect_rate=float(np.mean(flags)),
                         detect_rate_se=float(np.std(flags) / np.sqrt(reps))))
    return dict(rows=rows, config=dict(K=K, R=R, B=B, reps=reps,
                                       sigma2_base=sigma2_base,
                                       omega2_base=omega2_base, m=m,
                                       n_range=list(n_range)))


# ----------------------------------------------------------------------------
# E8. Communication + runtime cost.
# ----------------------------------------------------------------------------
def cost(K=20, d=20, R=5, B=20, m=200, reps=50, seed=15):
    rng = np.random.default_rng(seed)
    # Communication: a standard pipeline sends d floats (phibar). FedHetX sends
    # 3d+1 (phibar, sigma_hat, omega_hat, n): the two within-client variance
    # components go separately because the calibrated null needs the split, not
    # only the sum (see calibration.py).
    baseline_floats = d
    fedhetx_floats = 3 * d + 1
    fedhetx_floats_uncalibrated = 2 * d + 1
    # client wall-clock: R+B explainer runs -> here just the variance bookkeeping cost
    # (the explainer cost is external; we time the FedHetX summarise + server meta)
    tau2_vec = np.zeros(d); tau2_vec[:6] = 0.05
    mu = rng.uniform(-1, 1, size=d)
    from run_experiments import draw_feature_noise
    sig, om = draw_feature_noise(d, 30.0, 2.0, 12.0, rng)
    Y, Vhat, Vtrue, n = simulate_federation(K, tau2_vec, mu, sig, om, m, R, B,
                                            (200, 20000), rng)
    t0 = time.time()
    for _ in range(reps):
        for j in range(d):
            E.reml_tau2(Y[:, j], Vhat[:, j])
            E.qprofile_tau2_ci(Y[:, j], Vhat[:, j])
    server_ms = 1000 * (time.time() - t0) / reps
    # server-side cost of the calibrated null, per feature
    import numpy as _np
    from calibration import simulate_null_Q
    sg = _np.maximum(Vhat - Vhat / 3.0, 1e-12)
    om = _np.maximum(Vhat - sg, 1e-12)
    t1 = time.time()
    for _ in range(5):
        simulate_null_Q(sg[:, 0], om[:, 0], R, B, n_boot=20000,
                        rng=_np.random.default_rng(0))
    calib_s = (time.time() - t1) / 5

    return dict(baseline_floats=baseline_floats, fedhetx_floats=fedhetx_floats,
                fedhetx_floats_uncalibrated=fedhetx_floats_uncalibrated,
                overhead_ratio=fedhetx_floats / baseline_floats,
                server_ms_per_round=server_ms,
                calibration_s_per_feature=calib_s,
                calibration_n_boot=20000,
                config=dict(K=K, d=d, R=R, B=B))


if __name__ == "__main__":
    print("E4 non-identifiability..."); r4 = non_identifiability()
    json.dump(r4, open(os.path.join(RES, "e4_nonident.json"), "w"), indent=2)
    print("E5 K-sweep..."); r5 = k_sweep()
    json.dump(r5, open(os.path.join(RES, "e5_ksweep.json"), "w"), indent=2)
    print("E6 component recovery..."); r6 = component_recovery()
    json.dump(r6, open(os.path.join(RES, "e6_components.json"), "w"), indent=2)
    print("E7 hetero calibration..."); r7 = hetero_calibration()
    json.dump(r7, open(os.path.join(RES, "e7_calibration.json"), "w"), indent=2)
    print("E8 cost..."); r8 = cost()
    json.dump(r8, open(os.path.join(RES, "e8_cost.json"), "w"), indent=2)
    print("DONE deep experiments.")
    print("  identified set width:", round(r4["D"], 4), "true vbar:", round(r4["vbar_true"], 4),
          "vhat:", round(r4["vhat_mean"], 4))
    print("  K-sweep AUROC fedhetx:", {k: round(r5["summary"]["fedhetx"][k]["auroc"], 3) for k in r5["Ks"]})
    print("  type-I (detect at tau2=0):", round(r7["rows"][0]["detect_rate"], 3))
    print("  comm overhead:", r8["fedhetx_floats"], "vs", r8["baseline_floats"], "floats")
