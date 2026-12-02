"""Run one seed of oracle_i2.run and save it, so seeds can run in parallel.

Usage: python oracle_i2_seed.py SEED OUTDIR
Aggregate with: python oracle_i2_seed.py --aggregate OUTDIR NSEEDS
Aggregation is identical to oracle_i2.py (__main__): mean and population sd over seeds.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if sys.argv[1] == "--aggregate":
    outdir, n = sys.argv[2], int(sys.argv[3])
    runs = [json.load(open(os.path.join(outdir, f"seed{s}.json"))) for s in range(n)]
    keys = list(runs[0]["tracking"].keys())
    agg = {k: np.array([r["tracking"][k] for r in runs]) for k in keys}
    res = runs[-1]
    res["multiseed"] = {k: dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v)), n_seeds=n,
                                per_seed=[float(x) for x in v]) for k, v in agg.items()}
    res["seeds"] = list(range(n))
    # per-feature means over seeds, used by make_fig_adult_corrected.py
    keys_f = ["oracle_I2", "I2_hat", "naive"]
    res["features_mean"] = [
        dict(feature=f["feature"], **{k: float(np.mean([r["features"][i][k] for r in runs])) for k in keys_f})
        for i, f in enumerate(runs[0]["features"])]
    res["fedhetx_beats_naive_seeds"] = int(sum(
        r["tracking"]["FedHetX_I2_vs_oracle_I2"] > r["tracking"]["naive_vs_oracle_I2"] for r in runs))
    json.dump(res, open(os.path.join(outdir, "oracle_i2_adult.json"), "w"), indent=2)
    for k in agg:
        print(f"{k:26s}: {np.nanmean(agg[k]):+.3f} +/- {np.nanstd(agg[k]):.3f}  per-seed {np.round(agg[k],3).tolist()}")
else:
    import oracle_i2
    s, outdir = int(sys.argv[1]), sys.argv[2]
    r = oracle_i2.run(seed=s)
    json.dump(r, open(os.path.join(outdir, f"seed{s}.json"), "w"), indent=2)
    print("done", s, r["tracking"], round(r["runtime_s"]))
