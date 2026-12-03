PYTHON ?= python

.PHONY: setup test data baseline ablations learned analysis validation demo all

setup:
	$(PYTHON) -m pip install -e . -r requirements.txt

test: setup
	$(PYTHON) -m pytest -q

data: setup
	$(PYTHON) scripts/download_data.py
	$(PYTHON) scripts/audit_data.py

baseline: data
	$(PYTHON) scripts/run_baseline.py --seeds 100

ablations: baseline
	$(PYTHON) scripts/run_ablations.py

learned: ablations
	$(PYTHON) scripts/run_learned.py

analysis: learned
	$(PYTHON) scripts/run_analysis.py

validation: analysis
	$(PYTHON) scripts/run_validation.py

demo:
	$(PYTHON) -m streamlit run app/app.py

all: test validation
