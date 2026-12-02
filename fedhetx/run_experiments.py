"""
Real Monte-Carlo experiments for the FedHetX paper.

Everything here simulates DIRECTLY from the paper's generative model
(Definition 1), with ground-truth heterogeneity that WE set, then runs the
estimators and scores them. These are real computed numbers -- nothing is
hand-entered. Ground truth is known by construction, which is exactly why this
is a valid first experiment (paper Q1, Q2).

Generative model per feature j (diagonal T, i.e. per-feature analysis):
    theta_{k}   = mu + eta_k,           eta_k   ~ N(0, tau2)               (signal)
    phibar_k^inf= theta_k + eps_k,      eps_k   ~ N(0, sigma2_samp / n_k)  (data noise)
    single run  = phibar_k^inf + xi,    xi      ~ N(0, omega2 / m)         (explainer noise)

FedHetX client protocol (Assumption 1, Algorithm 1):
    - R reseeded runs on the SAME data  -> estimate explainer noise omega2/m
    - B bootstrap runs (resampled data) -> estimate total local noise
    - difference identifies the finite-sample component
    - report (phibar_k, vhat_k, n_k); server runs per-feature meta-analysis.

Outputs: results/*.json + results/*.csv used to fill the paper tables/figures.
"""
from __future__ import annotations
import json
import numpy as np
from dataclasses import dataclass, asdict
from sklearn.metrics import roc_auc_score

import estimators as E


# --------------------------------------------------------------------------- #
#  Client-side FedHetX replication: returns phibar_k and estimated vhat_k       #
# --------------------------------------------------------------------------- #
def fedhetx_client(theta_k, n_k, sigma2_samp, omega2, m, R, B, rng):
    """
    Simulate one client's replication protocol for ONE feature.
    Returns (phibar_k, vhat_k, true_vk) where true_vk = Var(phibar_k) exactly.
    """
    v_samp = sigma2_samp / n_k          # finite-sample variance component
    v_expl = omega2 / m                 # explainer variance component (per run)

    # the client's actual (frozen) finite-sample offset for its real dataset
    eps_real = rng.normal(0.0, np.sqrt(v_samp))
    phibar_inf = theta_k + eps_real

    # (a) R reseeded runs: data fixed, explainer noise varies
    reseed = phibar_inf + rng.normal(0.0, np.sqrt(v_expl), size=R)
    phibar_k = reseed.mean()
    omega_hat = reseed.var(ddof=1) if R > 1 else 0.0          # ~ v_expl

    # (b) B bootstrap runs: resample data (new eps) + explainer noise
    eps_boot = rng.normal(0.0, np.sqrt(v_samp), size=B)
    boot = theta_k + eps_boot + rng.normal(0.0, np.sqrt(v_expl), size=B)
    total_hat = boot.var(ddof=1) if B > 1 else 0.0           # ~ v_samp + v_expl

    samp_hat = max(0.0, total_hat - omega_hat)               # finite-sample part
    vhat_k = samp_hat + omega_hat / R                        # Var(mean of R reseeds)
    vhat_k = max(vhat_k, 1e-8)

    true_vk = v_samp + v_expl / R
    return phibar_k, vhat_k, true_vk


def simulate_federation(K, tau2_vec, mu_vec, sigma2_vec, omega2_vec, m, R, B,
                        n_range, rng):
    """
    Build a full synthetic federation of K clients over d features.

    sigma2_vec, omega2_vec are PER-FEATURE noise scales: real attribution
    features differ in magnitude and estimator variance, so a homogeneous but
    intrinsically noisy feature can masquerade as heterogeneous under the naive
    measure. This confound is precisely what the decomposition must handle.

    Returns Y (K,d) phibars, Vhat (K,d) est. variances, Vtrue (K,d), n (K,).
    """
    d = tau2_vec.size
    n = np.exp(rng.uniform(np.log(n_range[0]), np.log(n_range[1]), size=K))
    Y = np.zeros((K, d)); Vhat = np.zeros((K, d)); Vtrue = np.zeros((K, d))
    for k in range(K):
        theta_k = mu_vec + rng.normal(0.0, np.sqrt(tau2_vec))   # per-feature signal
        for j in range(d):
            yk, vk, tvk = fedhetx_client(theta_k[j], n[k], sigma2_vec[j],
                                         omega2_vec[j], m, R, B, rng)
            Y[k, j] = yk; Vhat[k, j] = vk; Vtrue[k, j] = tvk
    return Y, Vhat, Vtrue, n


def draw_feature_noise(d, sigma2_base, omega2_base, spread, rng):
    """Per-feature noise scales spanning ~`spread`x, log-uniform."""
    lo, hi = 1.0, spread
    s = np.exp(rng.uniform(np.log(lo), np.log(hi), size=d))
    o = np.exp(rng.uniform(np.log(lo), np.log(hi), size=d))
    return sigma2_base * s, omega2_base * o


# --------------------------------------------------------------------------- #
#  Baselines & methods for tau^2 per feature                                    #
# --------------------------------------------------------------------------- #
def naive_dispersion_tau2(y, v):
    """Current implicit practice: raw cross-client variance, ignoring v."""
    return float(np.var(y, ddof=1))


def fedshap_consensus_tau2(y, v, n):
    """
    The aggregation rule used by published federated-SHAP pipelines.

    Those systems form a single global explanation as the sample-size-weighted
    mean of the client attribution vectors and read the spread around it as
    client disagreement (Ducange et al. 2026; Bonsignori et al. 2026; Corbucci
    et al. 2023). We reimplement that aggregation step and score the resulting
    weighted between-client dispersion as a heterogeneity estimate; this is our
    reimplementation of the published aggregation rule, not of any complete
    published system.

        mu_w    = sum_k n_k y_k / sum_k n_k
        tau2hat = sum_k n_k (y_k - mu_w)^2 / (sum_k n_k - sum_k n_k^2/sum_k n_k)

    (the reliability-weighted unbiased variance, which reduces to the ordinary
    sample variance when all n_k are equal).
    """
    w = np.asarray(n, dtype=float)
    sw = w.sum()
    mu_w = float(np.sum(w * y) / sw)
    denom = sw - np.sum(w ** 2) / sw
    if denom <= 0:
        return float(np.var(y, ddof=1))
    return float(np.sum(w * (y - mu_w) ** 2) / denom)


def size_regression_tau2(y, v, n):
    """
    Regress squared deviations on 1/n_k (Corollary 2). Intercept estimates the
    non-sample dispersion (tau2 + explainer); slope estimates sigma2_samp.
    """
    ybar = y.mean()
    s = (y - ybar) ** 2
    x = 1.0 / n
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, s, rcond=None)
    intercept = coef[0]
    return max(0.0, float(intercept))


# --------------------------------------------------------------------------- #
#  Q1: recovery of planted heterogeneity                                        #
# --------------------------------------------------------------------------- #
def _paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    return dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(d.size)))


def experiment_Q1(reps=400, K=20, d=20, n_hetero=6,
                  tau2_level=0.05, sigma2_base=30.0, omega2_base=2.0,
                  noise_spread=12.0, m=200,
                  R=5, B=20, n_range=(200, 20000), seed=1):
    rng = np.random.default_rng(seed)
    methods = ["Naive dispersion", "Federated-SHAP averaging", "Size regression",
               "FedHetX-DL", "FedHetX-PM", "FedHetX-REML", "Oracle v_k"]
    bias = {mth: [] for mth in methods}
    rmse = {mth: [] for mth in methods}
    auroc = {mth: [] for mth in methods}
    bias0 = {mth: [] for mth in methods}; rmse0 = {mth: [] for mth in methods}
    auroc_pq = []
    vbar_all = []          # typical true within-client variance, per repetition

    for _ in range(reps):
        tau2_vec = np.zeros(d)
        S = rng.choice(d, size=n_hetero, replace=False)
        tau2_vec[S] = tau2_level
        labels = (tau2_vec > 0).astype(int)
        mu_vec = rng.uniform(-1.0, 1.0, size=d)
        sigma2_vec, omega2_vec = draw_feature_noise(
            d, sigma2_base, omega2_base, noise_spread, rng)

        Y, Vhat, Vtrue, n = simulate_federation(
            K, tau2_vec, mu_vec, sigma2_vec, omega2_vec, m, R, B, n_range, rng)

        vbar_all.append(float(np.mean(Vtrue)))
        est = {mth: np.zeros(d) for mth in methods}
        score = {mth: np.zeros(d) for mth in methods}   # for AUROC
        pq_score = np.zeros(d)
        for j in range(d):
            y, vh, vt = Y[:, j], Vhat[:, j], Vtrue[:, j]
            est["Naive dispersion"][j] = naive_dispersion_tau2(y, vh)
            est["Federated-SHAP averaging"][j] = fedshap_consensus_tau2(y, vh, n)
            est["Size regression"][j] = size_regression_tau2(y, vh, n)
            est["FedHetX-DL"][j] = E.dl_tau2(y, vh)
            est["FedHetX-PM"][j] = E.pm_tau2(y, vh)
            est["FedHetX-REML"][j] = E.reml_tau2(y, vh)
            est["Oracle v_k"][j] = E.reml_tau2(y, vt)
            # detection score: every method is ranked by its own tau2 estimate.
            # The Q-test p-value ranking is recorded separately (auroc_Q_pvalue).
            _, _, pQ = E.cochran_Q(y, vh)
            pq_score[j] = -np.log(max(pQ, 1e-12))
            for mth in methods:
                score[mth][j] = est[mth][j]

        for mth in methods:
            err = est[mth][S] - tau2_level                 # bias on hetero features
            bias[mth].append(err.mean())
            rmse[mth].append(np.sqrt((err ** 2).mean()))
            null_est = np.delete(est[mth], S)              # 14 null features, truth 0
            bias0[mth].append(null_est.mean())
            rmse0[mth].append(np.sqrt((null_est ** 2).mean()))
            try:
                auroc[mth].append(roc_auc_score(labels, score[mth]))
            except ValueError:
                auroc[mth].append(np.nan)
        auroc_pq.append(roc_auc_score(labels, pq_score))

    rows = {}
    for mth in methods:
        rows[mth] = dict(
            bias=float(np.mean(bias[mth])),
            bias_sd=float(np.std(bias[mth])),
            rmse=float(np.mean(rmse[mth])),
            rmse_sd=float(np.std(rmse[mth])),
            auroc=float(np.nanmean(auroc[mth])),
            auroc_sd=float(np.nanstd(auroc[mth])),
            bias_null=float(np.mean(bias0[mth])), rmse_null=float(np.mean(rmse0[mth])),
            # standard ERRORS of the reported means (reps independent)
            bias_se=float(np.std(bias[mth]) / np.sqrt(reps)),
            rmse_se=float(np.std(rmse[mth]) / np.sqrt(reps)),
            auroc_se=float(np.nanstd(auroc[mth]) / np.sqrt(reps)),
        )
    return dict(config=dict(reps=reps, K=K, d=d, n_hetero=n_hetero,
                            tau2_level=tau2_level, sigma2_base=sigma2_base,
                            omega2_base=omega2_base, noise_spread=noise_spread,
                            m=m, R=R, B=B, n_range=n_range,
                            vbar_true=float(np.mean(vbar_all))),
                auroc_Q_pvalue=float(np.mean(auroc_pq)),
                auroc_Q_pvalue_se=float(np.std(auroc_pq) / np.sqrt(reps)),
                paired_auroc_DL_minus_REML=_paired(auroc["FedHetX-DL"], auroc["FedHetX-REML"]),
                rows=rows)


# --------------------------------------------------------------------------- #
#  Q2: small-K behaviour (zero-truncation rate + tau^2 CI coverage)             #
# --------------------------------------------------------------------------- #
def experiment_Q2(reps=600, Ks=(5, 10, 20, 50),
                  tau2_true=0.03, sigma2_base=30.0, omega2_base=2.0, m=200,
                  R=5, B=20, n_range=(200, 20000), seed=2):
    rng = np.random.default_rng(seed)
    ests = ["DL", "PM", "REML", "REML+KH"]
    trunc = {e: {K: 0 for K in Ks} for e in ests}
    cover = {e: {K: 0 for K in Ks} for e in ests}
    mu_cover_kh = {K: 0 for K in Ks}      # KH vs Wald mu coverage (side result)
    mu_cover_wald = {K: 0 for K in Ks}
    total = {K: 0 for K in Ks}

    for K in Ks:
        for _ in range(reps):
            mu_true = float(rng.uniform(-1, 1))
            tau2_vec = np.array([tau2_true])
            # single feature at a fixed representative noise level
            sig = np.array([sigma2_base]); om = np.array([omega2_base])
            Y, Vhat, Vtrue, n = simulate_federation(
                K, tau2_vec, np.array([mu_true]), sig, om, m, R, B,
                n_range, rng)
            y, vh = Y[:, 0], Vhat[:, 0]

            t2 = dict(DL=E.dl_tau2(y, vh), PM=E.pm_tau2(y, vh),
                      REML=E.reml_tau2(y, vh))
            t2["REML+KH"] = t2["REML"]
            at0 = dict(DL=t2["DL"] <= 1e-8, PM=t2["PM"] <= 1e-8,
                       REML=E.reml_at_boundary(y, vh))  # REML: slope test, not threshold
            at0["REML+KH"] = at0["REML"]
            for e in ests:
                if at0[e]:
                    trunc[e][K] += 1

            # tau^2 CIs: DL -> Wald interval (common, poor at small K);
            # PM -> Q-profile; REML -> profile likelihood; REML+KH -> Q-profile.
            qp = E.qprofile_tau2_ci(y, vh)
            rl = E.reml_profile_tau2_ci(y, vh)
            dl_wald = E.dl_wald_tau2_ci(y, vh, t2["DL"])
            ci = dict(DL=dl_wald, PM=qp, REML=rl)
            ci["REML+KH"] = qp
            for e in ests:
                lo, hi = ci[e]
                if lo <= tau2_true <= hi:
                    cover[e][K] += 1

            # side result: mu CI coverage, KH vs Wald
            _, kh = E.knapp_hartung_ci(y, vh, t2["REML"])
            _, wa = E.wald_mu_ci(y, vh, t2["REML"])
            if kh[0] <= mu_true <= kh[1]:
                mu_cover_kh[K] += 1
            if wa[0] <= mu_true <= wa[1]:
                mu_cover_wald[K] += 1
            total[K] += 1

    def pct(d_):  # noqa
        return {K: 100.0 * d_[K] / total[K] for K in Ks}

    return dict(
        config=dict(reps=reps, Ks=list(Ks), tau2_true=tau2_true,
                    sigma2_base=sigma2_base, omega2_base=omega2_base,
                    m=m, R=R, B=B),
        trunc={e: pct(trunc[e]) for e in ests},
        cover={e: pct(cover[e]) for e in ests},
        mu_cover_kh=pct(mu_cover_kh),
        mu_cover_wald=pct(mu_cover_wald),
    )


# --------------------------------------------------------------------------- #
#  Q3-illustration: a single federation with injected shift -> per-feature I^2  #
# --------------------------------------------------------------------------- #
def experiment_Q3_illustration(K=20, d=12, shift_features=(2, 5, 9),
                               tau2_shift=0.08, sigma2_base=30.0,
                               omega2_base=2.0, noise_spread=12.0,
                               m=200, R=5, B=20, n_range=(200, 20000), seed=7):
    rng = np.random.default_rng(seed)
    tau2_vec = np.zeros(d)
    for j in shift_features:
        tau2_vec[j] = tau2_shift
    mu_vec = rng.uniform(-1, 1, size=d)
    sigma2_vec, omega2_vec = draw_feature_noise(
        d, sigma2_base, omega2_base, noise_spread, rng)
    # deliberately give two HOMOGENEOUS features high noise: they are the ones a
    # naive dispersion measure would falsely flag; FedHetX should not.
    noisy_decoys = [j for j in range(d) if j not in shift_features][:2]
    for j in noisy_decoys:
        sigma2_vec[j] = sigma2_base * noise_spread
    Y, Vhat, Vtrue, n = simulate_federation(
        K, tau2_vec, mu_vec, sigma2_vec, omega2_vec, m, R, B, n_range, rng)
    out = []
    for j in range(d):
        y, vh = Y[:, j], Vhat[:, j]
        t2 = E.reml_tau2(y, vh)
        vbar = float(np.mean(vh))
        I2 = t2 / (t2 + vbar) if (t2 + vbar) > 0 else 0.0
        lo, hi = E.qprofile_tau2_ci(y, vh)
        I2lo = lo / (lo + vbar) if (lo + vbar) > 0 else 0.0
        I2hi = hi / (hi + vbar) if (hi + vbar) > 0 else 0.0
        _, _, pQ = E.cochran_Q(y, vh)
        # naive "heterogeneity" = raw cross-client SD of phibar (no v correction),
        # normalised to [0,1] for plotting against I^2
        naive_raw = float(np.std(y, ddof=1))
        out.append(dict(j=j, tau2=t2, I2=I2, I2lo=I2lo, I2hi=I2hi,
                        pQ=pQ, naive_raw=naive_raw,
                        planted=bool(tau2_vec[j] > 0),
                        decoy=bool(j in noisy_decoys)))
    # normalise naive score to [0,1] so it is comparable to I^2 on the same axis
    mx = max(f["naive_raw"] for f in out) or 1.0
    for f in out:
        f["naive_norm"] = f["naive_raw"] / mx
    return dict(config=dict(K=K, d=d, shift_features=list(shift_features),
                            tau2_shift=tau2_shift, noisy_decoys=noisy_decoys),
                features=out)


def experiment_RB(reps=300, K=20, tau2_true=0.05,
                  RBs=((2, 4), (3, 6), (5, 10), (10, 20), (20, 40)),
                  sigma2_base=30.0, omega2_base=2.0, m=200,
                  n_range=(200, 20000), seed=3):
    """
    Empirically characterise the finite-(R,B) bias of hat tau^2 (backs Cor. 1):
    bias should shrink roughly as 1/min(R,B). REML estimator, single feature.
    """
    rng = np.random.default_rng(seed)
    rows = []
    ests = ("DL", "PM", "REML")
    for (R, B) in RBs:
        biases = {e: [] for e in ests}
        for _ in range(reps):
            mu_true = float(rng.uniform(-1, 1))
            Y, Vhat, Vtrue, n = simulate_federation(
                K, np.array([tau2_true]), np.array([mu_true]),
                np.array([sigma2_base]), np.array([omega2_base]), m, R, B,
                n_range, rng)
            y, vh = Y[:, 0], Vhat[:, 0]
            for e in ests:
                biases[e].append(E.ESTIMATORS[e](y, vh) - tau2_true)
        row = dict(R=R, B=B, min_rb=min(R, B), reps=reps)
        for e in ests:
            b = np.array(biases[e])
            row[f"bias_{e}"] = float(b.mean())
            row[f"bias_se_{e}"] = float(b.std() / np.sqrt(reps))
            row[f"rmse_{e}"] = float(np.sqrt((b ** 2).mean()))
        # the deployed estimator (Algorithm 1 line 15) is REML; these keys are
        # kept for backward compatibility with the figure scripts.
        row["bias"] = row["bias_REML"]
        row["abs_bias"] = abs(row["bias_REML"])
        row["bias_se"] = row["bias_se_REML"]
        row["rmse"] = row["rmse_REML"]
        rows.append(row)
    return dict(config=dict(reps=reps, K=K, tau2_true=tau2_true,
                            sigma2_base=sigma2_base, omega2_base=omega2_base,
                            estimator_plotted="REML"),
                rows=rows)


if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    resdir = os.path.join(here, "..", "results")
    os.makedirs(resdir, exist_ok=True)

    print("Running R,B bias sweep...", flush=True)
    rb = experiment_RB()
    json.dump(rb, open(os.path.join(resdir, "rb.json"), "w"), indent=2)
    print("Running Q1 (recovery)...", flush=True)
    q1 = experiment_Q1()
    json.dump(q1, open(os.path.join(resdir, "q1.json"), "w"), indent=2)
    print("Running Q2 (small-K)...", flush=True)
    q2 = experiment_Q2()
    json.dump(q2, open(os.path.join(resdir, "q2.json"), "w"), indent=2)
    print("Running Q3 illustration...", flush=True)
    q3 = experiment_Q3_illustration()
    json.dump(q3, open(os.path.join(resdir, "q3.json"), "w"), indent=2)
    print("DONE. results written to", os.path.abspath(resdir))
