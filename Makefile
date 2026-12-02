# One-command reproduction. Run from the repository root, inside the pinned venv.
# Seed-parallel scripts are fastest thread-pinned: OMP_NUM_THREADS=1 make grid
PY ?= python

.PHONY: test synthetic calib real grid figures reproduce

test:
	$(PY) -m pytest -q fedhetx/test_estimators.py fedhetx/test_calibration.py

synthetic:
	$(PY) fedhetx/run_experiments.py
	$(PY) fedhetx/deep_experiments.py
	$(PY) fedhetx/prop3_verify.py --reps 15000
	$(PY) fedhetx/revision_experiments.py
	$(PY) fedhetx/counterexample.py

calib:
	$(PY) fedhetx/null_calibration.py

real:
	$(PY) fedhetx/real_data_experiment.py
	$(PY) fedhetx/adult_natural.py
	$(PY) fedhetx/bank_experiment.py
	$(PY) fedhetx/heart_experiment.py
	$(PY) fedhetx/fedavg_experiment.py
	$(PY) fedhetx/femnist_experiment.py
	$(PY) fedhetx/real_data_general.py
	$(PY) fedhetx/stability_sweep.py
	$(PY) fedhetx/effect_size_adult.py
	$(PY) fedhetx/cost_timing.py --seeds 5

grid:
	$(PY) fedhetx/oracle_i2.py --seeds 10
	$(PY) fedhetx/adult_kruskal.py
	$(PY) fedhetx/bank_oracle_i2.py
	$(PY) fedhetx/heart_oracle_i2.py

figures:
	$(PY) fedhetx/make_figures.py
	$(PY) fedhetx/make_figures2.py
	$(PY) fedhetx/make_figures3.py
	$(PY) fedhetx/make_fig_mnist.py
	$(PY) fedhetx/make_fig_adult_corrected.py

reproduce: test synthetic calib real grid figures
