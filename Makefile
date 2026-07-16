# FedHetX — reproduction targets.
#
#   make test        run the estimator correctness tests (fast, no data download)
#   make synthetic   Q1/Q2, (R,B) sweep, deep battery, misspecification, FDR
#   make real        Adult, credit-g, permutation explainer, FedAvg, MNIST+IG
#   make figures     regenerate every figure from results/
#   make paper       compile main.pdf and supplementary.pdf
#   make anon        build AND leak-check the anonymised supplementary zip
#   make all         everything (~15 min, CPU only)
#
# Datasets are fetched from OpenML on first run; an internet connection is
# required once. Every entry point sets an explicit seed.

PY := python
C  := code

.PHONY: all test synthetic real figures paper anon clean

all: test synthetic real figures paper

test:
	cd $(C) && $(PY) test_estimators.py

synthetic:
	cd $(C) && $(PY) run_experiments.py
	cd $(C) && $(PY) deep_experiments.py
	cd $(C) && $(PY) misspecification.py
	cd $(C) && $(PY) fdr_dependence.py

real:
	cd $(C) && $(PY) real_data_experiment.py
	cd $(C) && $(PY) real_data_general.py
	cd $(C) && $(PY) fedavg_experiment.py
	cd $(C) && $(PY) femnist_experiment.py
	cd $(C) && $(PY) hole2_bootstrap.py

figures:
	cd $(C) && $(PY) make_figures.py
	cd $(C) && $(PY) make_figures2.py
	cd $(C) && $(PY) make_fig_mnist.py

paper:
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode supplementary.tex

anon:
	cd $(C) && $(PY) make_anon_bundle.py
	cd $(C) && $(PY) check_anon.py

clean:
	rm -f *.aux *.log *.out *.blg *.bbl *.synctex.gz *.spl
	rm -rf anon fedhetx_anonymous_supplement.zip
