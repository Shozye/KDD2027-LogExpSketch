VENV = .venv
PY = $(VENV)/bin/python
PIP = $(VENV)/bin/pip

.PHONY: install test bench figures figures-appendix clean

$(VENV):
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip

# cmake/ninja come from PyPI wheels so no system install is needed;
# the PATH prefix makes pip's build use them.
install: $(VENV)
	$(PIP) install cmake ninja numpy matplotlib
	PATH="$(CURDIR)/$(VENV)/bin:$$PATH" $(PIP) install -e .

# Regression test: RSE of every gated configuration must stay within
# 1.5x of its theoretical value (non-zero exit code on failure).
test:
	$(PY) benchmark/query_reducibility.py
	$(PY) benchmark/compare_memory_budget.py --budgets 1024 4096 --trials 100 --check
	$(PY) benchmark/periodicity_check.py --trials 200
	$(PY) benchmark/tie_correction_check.py --trials 300
	$(PY) benchmark/multiway_reconstruction_check.py --trials 400
	$(PY) benchmark/multiway_expression.py --trials 100 --check --tag=-gate
	$(PY) benchmark/multiway_scaling.py --p-min 4 --p-max 6 --rho 0.10 \
	  --trials 100 --cost-p-max 0 --check --tag=-gate

# Full memory-budget comparison across budgets (Figure 8 of the paper).
bench:
	$(PY) benchmark/compare_memory_budget.py --trials 200

# Paper figures (main body and appendix). Output goes to figures/out
# by default; use OUT=path to override.
OUT ?= figures/out
figures:
	cd figures && $(abspath $(PY)) make_figures.py --out $(abspath $(OUT))

figures-appendix:
	cd figures && $(abspath $(PY)) make_appendix_figures.py --out $(abspath $(OUT))

clean:
	rm -rf $(VENV) build dist *.egg-info
