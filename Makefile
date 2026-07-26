# FedHetX -- reproduction entry points.
#
#   make test       correctness tests for the estimator library      (~2 s)
#   make synthetic  Q1, Q2, the (R,B) sweep, and the deep battery E4-E8
#   make real       Adult / Bank / Heart / credit-g / FedAvg / MNIST audits
#   make grid       the cross-dataset signal-fraction cells (supplement Table 1)
#   make figures    regenerate every figure from results/*.json
#   make reproduce  test + synthetic + real + grid + figures   <-- reviewers start here
#
#   make paper      compile the manuscript, supplement and checklist (needs Paper/)
#   make all        reproduce + paper
#   make audit      static LaTeX audit (labels, refs, captions, citations)
#   make refs       verify references.bib against CrossRef / arXiv  (network)
#   make anon       build and leak-check the anonymous supplement zip
#   make clean      remove build artifacts (never touches results/)
#
# `make reproduce` needs no LaTeX and no Paper/ directory, so it works from the
# anonymous supplement zip. Budget ~2 h on a 6-core laptop; the KernelSHAP
# audits dominate. Individual per-script runtimes are in fedhetx/ENVIRONMENT.md.
#
# Requires the pinned environment: pip install -r fedhetx/requirements.txt
# See fedhetx/ENVIRONMENT.md -- shap needs numpy<2.

PY      ?= python
PKG      = fedhetx
PAPERDIR = Paper

.PHONY: all reproduce test audit refs synthetic real grid figures paper anon clean help

help:
	@sed -n '2,20p' Makefile

test:
	$(PY) -m pytest -q

audit:
	$(PY) $(PKG)/audit_tex.py

refs:
	$(PY) $(PKG)/verify_refs.py

synthetic:
	$(PY) $(PKG)/run_experiments.py
	$(PY) $(PKG)/deep_experiments.py

real:
	$(PY) $(PKG)/real_data_experiment.py
	$(PY) $(PKG)/real_data_general.py
	$(PY) $(PKG)/adult_natural.py
	$(PY) $(PKG)/bank_experiment.py
	$(PY) $(PKG)/heart_experiment.py
	$(PY) $(PKG)/fedavg_experiment.py
	$(PY) $(PKG)/femnist_experiment.py
	$(PY) $(PKG)/hole2_bootstrap.py

grid:
	$(PY) $(PKG)/oracle_i2.py
	$(PY) $(PKG)/bank_oracle_i2.py
	$(PY) $(PKG)/heart_oracle_i2.py
	$(PY) $(PKG)/adult_kruskal.py

figures:
	$(PY) $(PKG)/make_figures.py
	$(PY) $(PKG)/make_figures2.py
	$(PY) $(PKG)/make_fig_mnist.py

paper:
	cd $(PAPERDIR) && pdflatex -interaction=nonstopmode FedHetX.tex
	cd $(PAPERDIR) && bibtex FedHetX
	cd $(PAPERDIR) && pdflatex -interaction=nonstopmode FedHetX.tex
	cd $(PAPERDIR) && pdflatex -interaction=nonstopmode FedHetX.tex
	cd $(PAPERDIR) && pdflatex -interaction=nonstopmode supplementary.tex
	cd $(PAPERDIR) && pdflatex -interaction=nonstopmode supplementary.tex
	cd $(PAPERDIR) && pdflatex -interaction=nonstopmode ReproducibilityChecklist.tex

reproduce: test synthetic real grid figures

all: reproduce paper

anon:
	$(PY) $(PKG)/make_anon_bundle.py

clean:
	rm -rf $(PKG)/__pycache__ .pytest_cache .mypy_cache anon
	rm -f $(PAPERDIR)/*.aux $(PAPERDIR)/*.log $(PAPERDIR)/*.blg \
	      $(PAPERDIR)/*.bbl $(PAPERDIR)/*.out $(PAPERDIR)/*.synctex.gz
