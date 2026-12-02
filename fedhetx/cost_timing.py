"""Client wall-clock of the complete K=10 Adult KernelSHAP audit (main text, Overhead).

Runs real_data_experiment.run() serially at (R,B)=(3,6) and (5,10) over several
seeds and records each runtime. Serial on purpose: parallel runs would contend
for cores and inflate wall-clock.
    python fedhetx/cost_timing.py --seeds 5   ->  results/cost_timing.json
"""
import os, sys, json, argparse, platform
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"            # single thread, set before numpy loads
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_data_experiment import run

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
args = ap.parse_args()

out = dict(note="client wall-clock of the full K=10 Adult audit, serial, one process",
           threads=1, clients=10, cpu=platform.processor(), budgets={})
for R, B in [(3, 6), (5, 10)]:
    times = []
    for s in range(args.seeds):
        res = run(R=R, B=B, seed=s)
        times.append(float(res["runtime_s"]))
        print(f"(R,B)=({R},{B}) seed {s}: {times[-1]:.1f}s", flush=True)
    out["budgets"][f"{R},{B}"] = dict(R=R, B=B, seeds=list(range(args.seeds)),
                                      runtime_s=times, mean=float(np.mean(times)),
                                      min=float(np.min(times)), max=float(np.max(times)))

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "cost_timing.json")
json.dump(out, open(path, "w"), indent=2)
print("saved", path)
