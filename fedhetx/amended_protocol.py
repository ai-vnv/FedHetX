"""
Magnitude gate and stability rule for the audit protocol.

Two mitigations that currently live only in prose are promoted into the
protocol itself, and then evaluated:

  (G) MAGNITUDE GATE. A feature is eligible to be flagged only if its pooled
      attribution magnitude is at least `gate` x the largest feature's. This
      targets the MNIST pathology: I^2 and Q are scale-free, so background
      regions with ~zero attribution can be "significantly heterogeneous".

  (S) STABILITY RULE. With S independent seeds, flag a feature only if it is
      flagged in >= `stab` of them. This targets the Jaccard-0.62 instability:
      borderline features flip seed to seed.

Evaluated by:
  1. MNIST: apply (G) to the saved audit; do the negligible-magnitude flags go
     away, and is the injected region retained? Sweep the gate threshold.
  2. Adult/FedAvg: run 10 seeds, split into two DISJOINT groups of 5, apply
     (S) within each group, and compare the two outputs. If the rule works,
     the two groups should agree far better than raw per-seed runs (Jaccard
     0.62). This is an honest test: the two groups share no seeds.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


# ---------------------------------------------------------------- (G) on MNIST
def mnist_gate_sweep():
    r = json.load(open(os.path.join(RES, "mnist_fedavg_ig.json")))
    F = r["features"]
    mag = np.array([f["rel_magnitude"] for f in F])
    sig = np.array([f["p_adj_cal"] <= 0.05 for f in F])       # calibrated null
    inj = np.array([f["injected"] for f in F])
    print("MNIST — magnitude gate sweep (49 superpixels)")
    print(f"  {'gate':>6} {'flagged':>8} {'negligible flags':>17} {'injected kept':>14}")
    rows = []
    for g in (0.0, 0.01, 0.05, 0.10, 0.20, 0.30):
        elig = mag >= g
        flag = sig & elig
        negl = int((flag & (mag < 0.05)).sum())
        rows.append(dict(gate=g, flagged=int(flag.sum()), negligible=negl,
                         injected_kept=bool((flag & inj).any())))
        print(f"  {g:>6.2f} {int(flag.sum()):>8} {negl:>17} "
              f"{str(bool((flag & inj).any())):>14}")
    json.dump(rows, open(os.path.join(RES, "amended_mnist_gate.json"), "w"), indent=2)
    return rows


# ---------------------------------------------------------------- (S) on Adult
def adult_stability(seeds=range(10), stab=0.8):
    import fedavg_experiment as F
    runs = []
    for s in seeds:
        r = F.run(seed=s)
        flagged = {f["feature"] for f in r["features"] if f["flag_cal"]}
        runs.append(flagged)
        print(f"  seed {s}: {len(flagged)} flagged", flush=True)

    def raw_jaccard(sets):
        i = set.intersection(*sets); u = set.union(*sets)
        return len(i) / len(u) if u else 1.0

    def amended(sets, thresh):
        names = set().union(*sets)
        freq = {n: sum(n in s for s in sets) / len(sets) for n in names}
        return {n for n, f in freq.items() if f >= thresh}

    g1, g2 = runs[:5], runs[5:]
    a1, a2 = amended(g1, stab), amended(g2, stab)
    inter = a1 & a2; union = a1 | a2
    j_amended = len(inter) / len(union) if union else 1.0
    out = dict(raw_jaccard_all10=raw_jaccard(runs),
               group1=sorted(a1), group2=sorted(a2),
               amended_jaccard=j_amended, stab=stab,
               per_seed_sizes=[len(s) for s in runs])
    print(f"\n  raw per-seed Jaccard (all 10 seeds)      : {out['raw_jaccard_all10']:.2f}")
    print(f"  amended rule, group A (seeds 0-4)        : {sorted(a1)}")
    print(f"  amended rule, group B (seeds 5-9)        : {sorted(a2)}")
    print(f"  Jaccard BETWEEN the two amended outputs  : {j_amended:.2f}")
    json.dump(out, open(os.path.join(RES, "amended_adult_stability.json"), "w"), indent=2)
    return out


if __name__ == "__main__":
    mnist_gate_sweep()
    print()
    print("Adult/FedAvg — stability rule (two disjoint groups of 5 seeds)")
    adult_stability()
