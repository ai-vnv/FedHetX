"""
Shift-magnitude power curve for the Adult audit (paper Q3 config).

The paper reports one operating point (shift_scale=1.8). A reviewer will ask:
how big does the injected shift have to be before FedHetX detects it? This
sweeps shift_scale over {1.1 ... 2.5} at 3 seeds each, using the EXACT audit
in real_data_experiment.run() (same K=10, R=3, B=6, m=100 config), and reports
per-scale detection of the two injected features plus the false-flag count on
the six non-injected ones.

Writes results/power_curve_adult.json.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_data_experiment import run, SHIFT_FEATURES

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
SCALES = [1.1, 1.3, 1.5, 1.8, 2.1, 2.5]
SEEDS = [0, 1, 2]


def main():
    rows = []
    t0 = time.time()
    for scale in SCALES:
        for seed in SEEDS:
            print(f"\n=== shift_scale={scale} seed={seed} "
                  f"({(time.time()-t0)/60:.1f} min elapsed) ===", flush=True)
            res = run(shift_scale=scale, seed=seed)
            inj = [f for f in res["features"] if f["injected"]]
            oth = [f for f in res["features"] if not f["injected"]]
            rows.append(dict(
                shift_scale=scale, seed=seed,
                injected={f["feature"]: dict(p_adj=f["p_adj"], I2=f["I2"],
                                             flag=f["flag_fedhetx"])
                          for f in inj},
                n_injected_detected=sum(f["flag_fedhetx"] for f in inj),
                false_flags=[f["feature"] for f in oth if f["flag_fedhetx"]],
            ))
            json.dump(dict(scales=SCALES, seeds=SEEDS, runs=rows),
                      open(os.path.join(RES, "power_curve_adult.json"), "w"),
                      indent=2)   # checkpoint after every run

    print(f"\n{'scale':>6s} {'detected (of 2) per seed':>26s} {'false flags':>12s}")
    for scale in SCALES:
        rr = [r for r in rows if r["shift_scale"] == scale]
        det = [r["n_injected_detected"] for r in rr]
        ff = sum(len(r["false_flags"]) for r in rr)
        print(f"{scale:>6.1f} {str(det):>26s} {ff:>12d}")
    print(f"\ntotal runtime {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
