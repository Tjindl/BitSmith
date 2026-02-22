VENV   := .venv
PYTHON := $(VENV)/bin/python3
PIP    := $(VENV)/bin/pip

.PHONY: install benchmark benchmark-fast dashboard clean

## Set up the virtual environment and install dependencies
install:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo ""
	@echo "Done. Activate with:"
	@echo "  source .venv/bin/activate"

## Run the full benchmark (all methods × all bit-widths)
benchmark:
	$(PYTHON) scripts/run_benchmark.py

## Quick smoke-test: INT8 uniform only (~2 min on CPU)
benchmark-fast:
	$(PYTHON) scripts/run_benchmark.py --bits 8 --methods uniform

## Launch the Streamlit dashboard
dashboard:
	$(VENV)/bin/streamlit run dashboard/app.py

## Remove venv and cached bytecode
clean:
	rm -rf $(VENV) results/benchmark_results.json
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	@echo "Cleaned."
