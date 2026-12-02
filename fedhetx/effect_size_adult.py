"""
Detection power as a function of injected shift magnitude (Adult / KernelSHAP).

A single shift magnitude (1.8x on tabular, 2x on MNIST) describes one
arbitrary operating point. This sweeps the magnitude, including
`scale = 1.0`, which injects nothing and therefore measures the false-positive
behaviour of the pipeline on the same data.

For every (scale, seed) we record, for both injected features and for the six
non-injected ones:
    I2, chi^2 BH-adjusted p-value, calibrated BH-adjusted p-value, and the flag.

Output: results/effect_size_adult.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_data_experiment as A                                   # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

SCALES = (1.0, 1.2, 1.4, 1.6, 1.8, 2.2)
SEEDS = (0, 1, 2)


def main(scales=SCALES, seeds=SEEDS, R=3, B=6):
    t0 = time.time()
    rows = []
    for scale in scales:
        for seed in seeds:
            res = A.run(R=R, B=B, shift_scale=scale, seed=seed)
            rec = dict(scale=scale, seed=seed, features=[])
            for f in res["features"]:
                rec["features"].append(dict(
                    feature=f["feature"], injected=f["injected"],
                    I2=f["I2"], p_adj_chi2=f["p_adj"],
                    p_adj_cal=f["p_adj_cal"],
                    flag_chi2=f["flag_fedhetx"], flag_cal=f["flag_cal"]))
            rows.append(rec)
            inj = [f for f in rec["features"] if f["injected"]]
            print(f"  scale={scale} seed={seed}: injected flagged "
                  f"{sum(f['flag_cal'] for f in inj)}/2, "
                  f"non-injected flagged "
                  f"{sum((not f['injected']) and f['flag_cal'] for f in rec['features'])}/6"
                  f"  ({time.time()-t0:.0f}s)", flush=True)

    # summarise: detection rate of injected features, and false-flag rate
    summary = []
    for scale in scales:
        sel = [r for r in rows if r["scale"] == scale]
        det, fp, i2 = [], [], []
        for r in sel:
            inj = [f for f in r["features"] if f["injected"]]
            non = [f for f in r["features"] if not f["injected"]]
            det.append(np.mean([f["flag_cal"] for f in inj]))
            fp.append(np.mean([f["flag_cal"] for f in non]))
            i2.append(np.mean([f["I2"] for f in inj]))
        summary.append(dict(scale=scale, n_runs=len(sel),
                            detect_rate_injected=float(np.mean(det)),
                            flag_rate_noninjected=float(np.mean(fp)),
                            mean_I2_injected=float(np.mean(i2))))
        print(f"  SUMMARY scale={scale}: detect {summary[-1]['detect_rate_injected']:.2f} "
              f"other-flag {summary[-1]['flag_rate_noninjected']:.2f}", flush=True)

    out = dict(config=dict(scales=list(scales), seeds=list(seeds), R=R, B=B,
                           dataset="adult", explainer="kernelshap"),
               runs=rows, summary=summary, wall_seconds=time.time() - t0)
    json.dump(out, open(os.path.join(RES, "effect_size_adult.json"), "w"),
              indent=2)
    print("wrote results/effect_size_adult.json in %.0f s" % out["wall_seconds"])


if __name__ == "__main__":
    main()
