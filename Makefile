PYTHON ?= python3

.PHONY: test reproduce figures verify

test:
	$(PYTHON) scripts/run_tests.py

reproduce:
	$(PYTHON) scripts/run_experiments.py
	$(PYTHON) scripts/run_text_replay.py
	$(PYTHON) scripts/structural_diagnostics.py
	$(PYTHON) scripts/summarize.py
	$(PYTHON) scripts/make_figures.py

figures:
	$(PYTHON) scripts/make_figures.py

verify:
	$(PYTHON) scripts/verify_artifacts.py
