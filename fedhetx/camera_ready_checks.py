"""
Camera-ready checks on the real-data audits.

    python camera_ready_checks.py coupling RANK   # eps-xi correlation, one Adult client
    python camera_ready_checks.py boot SEED       # Adult audit, silo vs D_k bootstrap
    python camera_ready_checks.py fedavg          # FedAvg audit, 10 seeds, free/fixed plant
    python camera_ready_checks.py weighted SEED   # audit part of one oracle_i2.py seed
    python camera_ready_checks.py summary         # aggregates + statistics from stored files
"""
from __future__ import annotations
import itertools, json, os, sys, warnings
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
PARTS = os.path.join(RES, "check_parts")          # per-seed pieces


def load(name):
    return json.load(open(os.path.join(RES, name)))


def save(name, obj, folder=RES):
    os.makedirs(folder, exist_ok=True)
    json.dump(obj, open(os.path.join(folder, name), "w"), indent=1)


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def coupling(rank, n_sub=200, take=25, m=100, n_perm=20_000):
    """corr(eps, xi) itself. With d=8 there are 2^8-2=254 coalitions, so
    nsamples=254 is exact KernelSHAP and xi = (m=100 run) - (exact run)."""
    import shap
    from real_data_experiment import load_adult, mean_abs_shap, FEATURES
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(rank)
    X, y, occ = load_adult()
    model = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.1,
                                           random_state=0).fit(X.values, y)
    bg = X.values[rng.choice(len(X), 30, replace=False)]
    ex = shap.KernelExplainer(lambda A: model.predict_proba(A)[:, 1], bg)
    client = occ.value_counts().index[rank]
    base = X.values[occ.values == client]
    exact, noisy = [], []
    for b in range(n_sub):
        D = base[rng.choice(len(base), take, replace=False)]
        exact.append(mean_abs_shap(ex, D, 254, seed=1))
        noisy.append(mean_abs_shap(ex, D, m, seed=50_000 + b))
        if b == 0:   # exactness check: the seed must not matter at 254 coalitions
            assert np.allclose(exact[0], mean_abs_shap(ex, D, 254, seed=2), atol=1e-8)
    exact, noisy = np.array(exact), np.array(noisy)
    xi = noisy - exact
    feats = []
    for j, name in enumerate(FEATURES):
        e, x = exact[:, j], xi[:, j]
        r = np.corrcoef(e, x)[0, 1]
        null = np.array([np.corrcoef(e, rng.permutation(x))[0, 1] for _ in range(n_perm)])
        feats.append(dict(feature=name, r=float(r),
                          p=float((1 + (np.abs(null) >= abs(r)).sum()) / (n_perm + 1)),
                          xi_mean=float(x.mean()), xi_mean_se=float(x.std(ddof=1) / np.sqrt(n_sub)),
                          xi_mean_rel=float(x.mean() / e.mean()),            # kink bias / magnitude
                          xi_bias_over_sd=float(x.mean() / e.std(ddof=1)),   # kink bias / sampling sd
                          omega_share=float(x.var(ddof=1) / noisy[:, j].var(ddof=1))))
    save(f"coupling_{rank}.json", dict(client=client, n_sub=n_sub, take=take, m=m, features=feats), PARTS)


def boot(seed):
    import real_data_experiment as RD
    out = {}
    for mode in ("silo", "Dk"):
        r = RD.run(R=3, B=6, seed=seed, boot_from=mode)
        out[mode] = dict(I2={f["feature"]: f["I2"] for f in r["features"]},
                         cal=[f["feature"] for f in r["features"] if f["flag_cal"]],
                         chi2=[f["feature"] for f in r["features"] if f["flag_fedhetx"]],
                         Sigma=r["Sigma"], Omega=r["Omega"], Y=r["Y"], runtime_s=r["runtime_s"])
    save(f"boot_{seed}.json", out, PARTS)


def fedavg():
    import fedavg_experiment as F
    out = {}
    for arm, plant in (("seeded_plant", None), ("fixed_plant", 0)):
        rows = []
        for s in range(10):
            r = F.run(seed=s, plant_seed=plant)
            rows.append(dict(seed=s, shift_clients=r["config"]["shift_clients"],
                             cal=[f["feature"] for f in r["features"] if f["flag_cal"]],
                             chi2=[f["feature"] for f in r["features"] if f["flag"]]))
            print(arm, s, flush=True)
        out[arm] = dict(rows=rows)
        for kind in ("cal", "chi2"):
            sets = [set(x[kind]) for x in rows]

            def vote(g):
                return {n for n in set().union(*g) if sum(n in s for s in g) >= 0.8 * len(g)}
            splits = np.array([jaccard(vote([sets[i] for i in c]),
                                       vote([sets[i] for i in range(10) if i not in c]))
                               for c in itertools.combinations(range(10), 5) if 0 in c])
            out[arm][kind] = dict(
                all10=len(set.intersection(*sets)) / len(set.union(*sets)),
                mean_pairwise=float(np.mean([jaccard(a, b) for a, b in itertools.combinations(sets, 2)])),
                freq={n: sum(n in s for s in sets) for n in F.FEATS},
                n_splits=len(splits), split_mean=float(splits.mean()),
                split_min=float(splits.min()), split_identical=float((splits == 1).mean()))
    save("fedavg_stability10.json", out)


def weighted(seed):
    """Audit part of oracle_i2.run(seed): identical draws, reference calls stubbed."""
    import oracle_i2 as O
    import real_data_experiment as RD
    real, kept, per, ref = RD.mean_abs_shap, [], 4 + 25 * 5 + 5 + 10, 4 + 25 * 5

    def spy(ex, A, nsamples, seed):
        audit = len(kept) % per >= ref                # per client: reference calls, then audit calls
        kept.append(real(ex, A, nsamples, seed) if audit else np.zeros(A.shape[1]))
        return kept[-1]
    RD.mean_abs_shap = spy
    out = O.run(seed=seed)
    au = np.array(kept).reshape(10, per, -1)[:, ref:]
    Om = au[:, :5].var(1, ddof=1)
    save(f"audit_{seed}.json",
         dict(Y=au[:, :5].mean(1).tolist(), Omega=Om.tolist(),
              Sigma=np.maximum(au[:, 5:].var(1, ddof=1) - Om, 0).tolist(),
              naive=[f["naive"] for f in out["features"]]), PARTS)


def _test(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    t, p = stats.ttest_rel(a, b)
    half = stats.t.ppf(0.975, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size)
    return dict(n=int(d.size), diff=float(d.mean()), t=float(t), p=float(p),
                ci=[float(d.mean() - half), float(d.mean() + half)])


def summary():
    from run_experiments import fedshap_consensus_tau2
    out = {}
    # --- supplement G: same paired test for every signal-fraction cell ---
    g = {}
    runs = {n: load(f"oracle_i2_{n}.json")["runs"] for n in ("bank", "bank_R5B10", "heart")}
    runs["adult"] = [json.load(open(os.path.join(PARTS, f"oracle_{s}.json"))) for s in range(10)]
    for n, rs in runs.items():
        a = [r["tracking"]["FedHetX_I2_vs_oracle_I2"] for r in rs]
        b = [r["tracking"]["naive_vs_oracle_I2"] for r in rs]
        g[n] = dict(fed=a, naive=b, fed_sd1=float(np.std(a, ddof=1)), naive_sd1=float(np.std(b, ddof=1)),
                    mean_ref=float(np.mean([[f["oracle_I2"] for f in r["features"]] for r in rs])), **_test(a, b))
    out["signal_fraction_tests"] = g
    h = load("heart_natural.json")
    out["heart_natural_multiseed"] = h["multiseed"]

    # --- reference with the 300-record sampling error also removed ---
    rows = []
    for r in runs["adult"]:
        ref2, I2h, nav = [], [], []
        for f in r["features"]:
            t2 = max(f["tau2_true"] - f["vbar_true"] * 25 / 300, 0.0)
            ref2.append(t2 / (t2 + f["vbar_true"]))
            I2h.append(f["I2_hat"]); nav.append(f["naive"])
        rows.append([stats.spearmanr(I2h, ref2)[0], stats.spearmanr(nav, ref2)[0],
                     np.mean([f["vbar_true"] * 25 / 300 / max(f["tau2_true"], 1e-15) for f in r["features"]]),
                     np.median([f["vbar_true"] * 25 / 300 / max(f["tau2_true"], 1e-15) for f in r["features"]])])
    rows = np.array(rows)
    out["reference_sampling_corrected"] = dict(
        fed_mean=float(rows[:, 0].mean()), fed_sd=float(rows[:, 0].std()),
        naive_mean=float(rows[:, 1].mean()), naive_sd=float(rows[:, 1].std()),
        wins=int((rows[:, 0] > rows[:, 1]).sum()), median_removed_share=float(np.median(rows[:, 3])))

    # --- published rule on Adult: weights = silo sizes (explained counts are all 25) ---
    from real_data_experiment import load_adult, FEATURES, SHIFT_FEATURES
    _, _, occ = load_adult()
    sizes = occ.value_counts().values[:10].astype(float)
    rho = []
    for s in range(10):
        p = json.load(open(os.path.join(PARTS, f"audit_{s}.json")))
        Y, f = np.array(p["Y"]), runs["adult"][s]["features"]
        assert np.allclose(Y.std(0, ddof=1), [x["naive"] for x in f], atol=1e-9), s
        w = [fedshap_consensus_tau2(Y[:, j], None, sizes) for j in range(8)]
        rho.append(stats.spearmanr(w, [x["oracle_I2"] for x in f])[0])
    fed = g["adult"]["fed"]
    out["weighted_rule_adult"] = dict(rho=rho, mean=float(np.mean(rho)), sd=float(np.std(rho)),
                                      fed_wins=int(np.sum(np.array(fed) > rho)),
                                      fed_vs_weighted=_test(fed, rho), n_total=int(len(occ)),
                                      n_ten=int(sizes.sum()))
    ar = load("adult_real.json"); Y = np.array(ar["Y"])
    w = np.array([fedshap_consensus_tau2(Y[:, j], None, sizes) for j in range(8)])
    out["weighted_rule_adult_injected_rank"] = {n: int((w > w[FEATURES.index(n)]).sum() + 1) for n in SHIFT_FEATURES}
    nv = Y.var(0, ddof=1)
    out["naive_adult_injected_rank"] = {n: int((nv > nv[FEATURES.index(n)]).sum() + 1) for n in SHIFT_FEATURES}

    # --- explainer-noise share and zero-truncation rate per Table 2 audit ---
    nz = {}
    for n in ("adult_real", "fedavg", "real_adult_permutation", "real_credit-g_kernelshap", "mnist_fedavg_ig"):
        r = load(n + ".json"); S, O = np.array(r["Sigma"]), np.array(r["Omega"])
        with np.errstate(invalid="ignore"):
            share = np.nanmean(O / (S + O), axis=0)
        live = (S + O).sum(0) > 0
        nz[n] = dict(median_share=float(np.nanmedian(share[live])), max_share=float(np.nanmax(share[live])),
                     sigma_zero=float((S[:, live] == 0).mean()), sigma_zero_all=float((S == 0).mean()),
                     live=int(live.sum()))
    out["noise_shares"] = nz

    # --- D_k vs silo bootstrap, 10 seeds ---
    B = [json.load(open(os.path.join(PARTS, f"boot_{s}.json"))) for s in range(10)]
    bt = {}
    for mode in ("silo", "Dk"):
        bt[mode] = {k: {n: sum(n in b[mode][k] for b in B) for n in FEATURES} for k in ("cal", "chi2")}
        bt[mode]["mean_flags_cal"] = float(np.mean([len(b[mode]["cal"]) for b in B]))
        bt[mode]["mean_flags_chi2"] = float(np.mean([len(b[mode]["chi2"]) for b in B]))
    bt["mean_jaccard_cal"] = float(np.mean([jaccard(set(b["silo"]["cal"]), set(b["Dk"]["cal"])) for b in B]))
    bt["identical_cal"] = int(sum(set(b["silo"]["cal"]) == set(b["Dk"]["cal"]) for b in B))
    sg = np.array([[np.mean(b["Dk"]["Sigma"], 0), np.mean(b["silo"]["Sigma"], 0)] for b in B]).mean(0)
    bt["sigma_ratio_Dk_over_silo"] = dict(zip(FEATURES, (sg[0] / sg[1]).tolist()))
    bt["spearman_I2"] = float(np.mean([stats.spearmanr(list(b["silo"]["I2"].values()),
                                                       list(b["Dk"]["I2"].values()))[0] for b in B]))
    out["bootstrap_source"] = bt
    out["coupling"] = [json.load(open(os.path.join(PARTS, f"coupling_{k}.json"))) for k in (0, 4, 9)]
    save("camera_ready_checks.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    args = [int(a) for a in sys.argv[2:]]
    {"coupling": coupling, "boot": boot, "fedavg": fedavg,
     "weighted": weighted, "summary": summary}[sys.argv[1]](*args)
