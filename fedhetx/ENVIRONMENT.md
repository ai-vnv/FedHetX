# Reference environment

The released `results/*.json` were produced on the machine and software stack
below. Everything is CPU-only and single-threaded; no GPU is used anywhere in
the pipeline.

## Hardware

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 5600H (6 cores / 12 threads, Zen 3) |
| Architecture | x86-64 (AMD64) |
| Memory | 16 GB (13.9 GiB usable) |
| GPU | none used |

## Software

| Item | Value |
|---|---|
| OS | Windows 11 Pro, build 10.0.26200 |
| Python | 3.11.9 (CPython, MSC v.1938, 64-bit) |
| Package pins | see `requirements.txt` |

Exact package versions are pinned in [`requirements.txt`](requirements.txt):

```
numpy==1.26.4
scipy==1.11.4
scikit-learn==1.4.2
pandas==2.1.4
matplotlib==3.8.4
shap==0.44.0
joblib==1.4.2
```

## Reproducing

```bash
python -m venv .venv
.venv/Scripts/activate      # Windows;  source .venv/bin/activate on POSIX
pip install -r requirements.txt
```

**Both the `numpy` and the `shap` pin matter.**

* `numpy` must stay `<2`. `shap`'s colour helpers call `np.obj2sctype`, removed
  in NumPy 2.0, so every KernelSHAP experiment raises `AttributeError` on a
  NumPy 2.x interpreter before it computes anything.
* `shap` must be `0.44.0`. That is the version every file in `results/`
  was produced under; later 0.5x releases changed `KernelExplainer` internals
  and do not reproduce the released numbers.

Install into a clean virtual environment using the pins above rather than into
a system interpreter that may already carry NumPy 2.x.

To confirm the environment is equivalent before trusting a re-run: the fitted
Bank classifier is deterministic (`random_state=0`), so
`results/oracle_i2_bank*.json` must report `acc = 0.911538` for every seed. A
mismatch there means the stack differs and downstream numbers will not compare.

### Thread pinning is required, not optional

**Export `OMP_NUM_THREADS=1` before running anything.** Every experiment except
one is bit-reproducible regardless; the exception is `femnist_experiment.py`,
whose FedAvg training loop uses float32 BLAS calls whose reduction order depends
on the OpenMP thread count. Multi-threaded, the global model accuracy moves in
the fourth decimal and per-region \(\hat I^2\) values move by up to 0.055 --
enough to change borderline flags. Single-threaded, repeated runs agree exactly
(verified by running the audit twice and diffing every field). This constraint is also
recorded in the supplement.

The KernelSHAP audits are also faster single-threaded on a 6-core machine, since
five joblib workers each grabbing six OpenMP threads oversubscribes it.

The estimator library (`estimators.py`) and its test suite have no such
constraint and run on any NumPy ≥ 1.24.

## Runtime

The full reproduction (`make reproduce`) is roughly **2 hours** on the machine
above. The KernelSHAP audits dominate; the synthetic suite, the estimator tests
and the figures are minutes or seconds. Measured per stage:

| Stage | Time |
|---|---|
| `make test` | ~2 s |
| `make synthetic` | ~3 min (`run_experiments` 51 s + `deep_experiments` 118 s) |
| `make calib` | ~6 min (`null_calibration` 79 s + `revision_experiments` 245 s + `counterexample` 8 s) |
| `make real` | ~45 min |
| `make grid` | ~55 min |
| `make effect` | ~25 min (not part of `make reproduce`) |
| `make figures` | ~35 s |

Individual audits, from the `wall_seconds` / `runtime_s` fields recorded in each
output file: Adult natural 10.9 min, Bank 19.8 min, Adult signal-fraction
14.2 min, Heart signal-fraction 13.9 min, Adult input-space 4.2 min.

The signal-fraction audits are heavier, because each also builds a near-oracle
reference (`T_v` independent redraws per client). Measured wall-clock, 5 seeds
run concurrently with threads pinned (`OMP_NUM_THREADS=1`):

| Run | Budget | Wall |
|---|---|---|
| `bank_oracle_i2.py` | (R=3, B=6) | 1376 s |
| `bank_oracle_i2.py` | (R=5, B=10) | 2236 s |
| `heart_oracle_i2.py` | (R=5, B=10) | 834 s |

Cost scales with the number of instance-explanations,
`K · [(R+B)·per_client + oracle_R·oracle_per + T_v·R·per_client]`; the `T_v`
term dominates (≈68% at (5,10)). Pin threads before launching — five joblib
workers each grabbing six OpenMP threads on a 6-core machine oversubscribes it
and inflates wall-clock well past the figures above.
