UV ?= uv
PYTHON := $(UV) run python
LATEXMK ?= latexmk

.PHONY: setup summary precision figures paper audit validate clean-tex

setup:
	$(UV) sync

summary:
	$(PYTHON) -m inverse_study.summary

precision:
	$(PYTHON) -m inverse_study.precision_check

figures:
	$(PYTHON) run_experiments.py plots --seed 0

paper:
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error inverse_pinn_study.tex

audit:
	$(PYTHON) -m inverse_study.audit

validate:
	$(PYTHON) -m inverse_study.summary
	$(PYTHON) -m inverse_study.precision_check
	$(PYTHON) run_experiments.py plots --seed 0
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error inverse_pinn_study.tex
	$(PYTHON) -m inverse_study.audit

clean-tex:
	$(LATEXMK) -c inverse_pinn_study.tex
