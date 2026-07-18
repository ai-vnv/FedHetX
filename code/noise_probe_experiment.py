"""
NOISE-PROBE experiment: a ground-truth tau^2 = 0 feature on real data.

Motivation. The paper's capital-gain anecdote ("high naive dispersion, low I2,
correctly not flagged") turned out to be seed-dependent (results/cg_sweep.json,
results/stability_sweep.json), and capital-gain has no ground truth anyway. This
experiment constructs the missing ground truth on the SAME Adult-by-occupation
federation:

  * A synthetic feature `noise-probe` is drawn i.i.d. per row -- sparse (P(nonzero)
    = 0.08) and heavy-tailed (lognormal), mimicking capital-gain's structure --
    INDEPENDENT of the label, the occupation, and every other feature. Its
    distribution is therefore identical for every client.
  * The shared global model is f'(x) = (1-w) * f_HGB(x_real) + w * g(probe) with
    g(v) = v / (v + 5000) and w = 0.15, identical for all clients. Because both
    the probe's distribution and its role in f' are the same everywhere, every
    client's population-level attribution for the probe is the same:
    the TRUE between-client heterogeneity of `noise-probe` is tau^2 = 0
    BY CONSTRUCTION. (The real features keep their natural + injected
    heterogeneity; the injected shift features remain the positive controls.)
  * Sparsity at per_client = 25 explained instances makes the sample
    mean|SHAP| of the probe highly variable within a client, so its naive
    cross-client dispersion should be LARGE -- the homogeneous-but-noisy regime
    the paper claims FedHetX handles.

Prediction under the paper's claims: naive dispersion ranks `noise-probe` high;
FedHetX assigns it low I2 and does not flag it -- STABLY ACROSS SEEDS.
Whatever actually comes out is reported as-is.

Run:  python noise_probe_experiment.py            (10 seeds, ~15 min CPU)
      python noise_probe_experiment.py --seeds 3  (quick check)
Output: results/noise_probe.json
"""
from __future__ import annotations
import os, sys, time, json, argparse
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
import shap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E
import real_data_experiment as RD

PROBE_P = 0.06          # sparsity: P(nonzero); sparser -> noisier local mean|SHAP|
PROBE_MU, PROBE_SIG = 8.5, 1.4   # lognormal params for nonzero values (heavier tail)
PROBE_HALF = 2000.0     # half-saturation of the model's probe response (steeper g)
W = 0.45                # weight of the probe channel: large magnitude -> high naive
                        # dispersion from sampling, while the probe's DISTRIBUTION is
                        # identical across clients so true tau^2 = 0 by construction.


def g(v):
    return v / (v + PROBE_HALF)


def run(K_max=10, per_client=25, background=30, nsamples=100, R=5, B=10,
        shift_scale=1.8, shift_fraction=0.5, seed=0):
    rng = np.random.default_rng(seed)
    X, y, occ = RD.load_adult()
    n = len(X)

    # ---- the probe: i.i.d. per row, independent of everything ----
    probe_rng = np.random.default_rng(100_000 + seed)
    nz = probe_rng.random(n) < PROBE_P
    vals = np.zeros(n)
    vals[nz] = probe_rng.lognormal(PROBE_MU, PROBE_SIG, int(nz.sum()))
    Xa = np.column_stack([X.values, vals])
    FEATS = RD.FEATURES + ["noise-probe"]
    d = len(FEATS)
    n_real = len(RD.FEATURES)

    # ---- shared global model: real-feature HGB + known additive probe channel ----
    hp = dict(max_depth=4, max_iter=150, learning_rate=0.1, random_state=0)
    model = HistGradientBoostingClassifier(**hp).fit(X.values, y)

    def f(A):
        base = model.predict_proba(A[:, :n_real])[:, 1]
        return (1.0 - W) * base + W * g(A[:, -1])

    Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2,
                                          random_state=0, stratify=y)
    acc_heldout_real = float(HistGradientBoostingClassifier(**hp)
                             .fit(Xtr, ytr).score(Xte, yte))

    bg_idx = rng.choice(n, size=background, replace=False)
    explainer = shap.KernelExplainer(f, Xa[bg_idx])

    counts = occ.value_counts()
    clients = list(counts.index[:K_max])
    shift_clients = set(rng.choice(clients, size=int(len(clients) * shift_fraction),
                                   replace=False))
    shift_cols = [RD.FEATURES.index(fn) for fn in RD.SHIFT_FEATURES]

    Y = np.zeros((len(clients), d)); Vhat = np.zeros((len(clients), d))
    t0 = time.time()
    for ci, c in enumerate(clients):
        idx = np.where(occ.values == c)[0]
        base = Xa[idx]

        def maybe_shift(A):
            A = A.copy()
            if c in shift_clients:
                for col in shift_cols:
                    A[:, col] = A[:, col] * shift_scale
            return A

        take = min(per_client, len(base))
        exp_idx = rng.choice(len(base), size=take, replace=False)
        Xexp = maybe_shift(base[exp_idx])

        reseed = np.array([RD.mean_abs_shap(explainer, Xexp, nsamples,
                                            seed=1000 * ci + r) for r in range(R)])
        phibar = reseed.mean(axis=0)
        omega_hat = reseed.var(axis=0, ddof=1) if R > 1 else np.zeros(d)

        boots = []
        for b in range(B):
            bi = rng.choice(len(base), size=take, replace=True)
            Xb = maybe_shift(base[bi])
            boots.append(RD.mean_abs_shap(explainer, Xb, nsamples,
                                          seed=7000 * ci + b))
        boots = np.array(boots)
        total_hat = boots.var(axis=0, ddof=1) if B > 1 else np.zeros(d)

        samp_hat = np.maximum(0.0, total_hat - omega_hat)
        vhat = np.maximum(samp_hat + omega_hat / max(R, 1), 1e-10)
        Y[ci] = phibar; Vhat[ci] = vhat
        print(f"  client {ci+1}/{len(clients)} '{c}' n={len(base)} "
              f"shift={c in shift_clients} ({time.time()-t0:.1f}s)", flush=True)

    feats = []
    pvals = []
    for j in range(d):
        yj, vj = Y[:, j], Vhat[:, j]
        t2 = E.reml_tau2(yj, vj)
        vbar = float(np.mean(vj))
        I2 = t2 / (t2 + vbar) if (t2 + vbar) > 0 else 0.0
        lo, hi = E.qprofile_tau2_ci(yj, vj)
        _, _, pQ = E.cochran_Q(yj, vj)
        naive = float(np.std(yj, ddof=1))
        feats.append(dict(feature=FEATS[j], tau2=t2, I2=I2, pQ=pQ, naive=naive,
                          injected=bool(FEATS[j] in RD.SHIFT_FEATURES),
                          probe=bool(FEATS[j] == "noise-probe")))
        pvals.append(pQ)
    p = np.array(pvals); m = p.size; order = np.argsort(p)
    adj_sorted = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    padj = np.empty(m); padj[order] = np.clip(adj_sorted, 0, 1)
    mx = max(f_["naive"] for f_ in feats) or 1.0
    naive_rank = {f_["feature"]: r + 1 for r, f_ in
                  enumerate(sorted(feats, key=lambda z: -z["naive"]))}
    for f_, pa in zip(feats, padj):
        f_["p_adj"] = float(pa)
        f_["flag_fedhetx"] = bool(pa <= 0.05)
        f_["naive_norm"] = f_["naive"] / mx
        f_["naive_rank"] = naive_rank[f_["feature"]]

    return dict(
        config=dict(dataset="adult+noise-probe", K=len(clients), clients=clients,
                    probe_p=PROBE_P, probe_mu=PROBE_MU, probe_sig=PROBE_SIG,
                    probe_half=PROBE_HALF, w=W,
                    shift_clients=sorted(shift_clients),
                    shift_features=RD.SHIFT_FEATURES, shift_scale=shift_scale,
                    per_client=per_client, background=background,
                    nsamples=nsamples, R=R, B=B, seed=seed,
                    acc_heldout_realmodel=acc_heldout_real),
        features=feats, runtime_s=time.time() - t0)


def main(n_seeds=10):
    here = os.path.dirname(os.path.abspath(__file__))
    runs = []
    for s in range(n_seeds):
        print(f"=== seed {s} ===", flush=True)
        runs.append(run(seed=s))
    # aggregate
    agg = {}
    for r in runs:
        for f_ in r["features"]:
            a = agg.setdefault(f_["feature"], dict(
                injected=f_["injected"], probe=f_["probe"],
                I2=[], flag=[], naive_rank=[], naive_norm=[]))
            a["I2"].append(round(f_["I2"], 4))
            a["flag"].append(bool(f_["flag_fedhetx"]))
            a["naive_rank"].append(f_["naive_rank"])
            a["naive_norm"].append(round(f_["naive_norm"], 3))
    summary = {}
    for k, a in agg.items():
        I2 = np.array(a["I2"]); fl = np.array(a["flag"])
        summary[k] = dict(
            injected=a["injected"], probe=a["probe"],
            I2_mean=round(float(I2.mean()), 3), I2_sd=round(float(I2.std()), 3),
            I2_min=float(I2.min()), I2_max=float(I2.max()),
            flag_freq=f"{int(fl.sum())}/{len(fl)}",
            naive_rank_median=float(np.median(a["naive_rank"])),
            naive_norm_mean=round(float(np.mean(a["naive_norm"])), 3))
    out = dict(n_seeds=n_seeds, R=5, B=10, summary=summary,
               runs=[dict(config=r["config"], features=r["features"]) for r in runs])
    path = os.path.join(here, "..", "results", "noise_probe.json")
    json.dump(out, open(path, "w"), indent=2)
    print("\n=== NOISE-PROBE summary over", n_seeds, "seeds (R=5,B=10) ===")
    for k, s_ in summary.items():
        tag = "PROBE" if s_["probe"] else ("INJ  " if s_["injected"] else "     ")
        print(f"  {k:16s} {tag} I2 mean={s_['I2_mean']:.3f} sd={s_['I2_sd']:.3f} "
              f"range=[{s_['I2_min']:.3f},{s_['I2_max']:.3f}] "
              f"flagged {s_['flag_freq']} naive_rank~{s_['naive_rank_median']:.0f} "
              f"naive_norm~{s_['naive_norm_mean']:.2f}")
    print("Saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    main(a.seeds)
