VENV      := .venv
PYTHON    := $(VENV)/bin/python3
PIP       := $(VENV)/bin/pip
BUILD_DIR := build

.PHONY: install benchmark benchmark-fast dashboard engine engine-demo clean clean-engine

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

## Build the C++ inference engine (pybind11 installed via pip into the venv)
engine:
	mkdir -p $(BUILD_DIR)
	$(VENV)/bin/cmake . \
	  -B $(BUILD_DIR) \
	  -DCMAKE_BUILD_TYPE=Release \
	  -Dpybind11_DIR=$(shell $(PYTHON) -m pybind11 --cmakedir) \
	  -DCMAKE_OSX_ARCHITECTURES=arm64
	$(VENV)/bin/cmake --build $(BUILD_DIR) --target bitsmith_cpp -j4

## Export INT4 weights + run greedy generation demo
engine-demo: engine
	$(PYTHON) scripts/run_engine_demo.py

## Remove the virtualenv and cached results
clean:
	rm -rf $(VENV) results/benchmark_results.json
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	@echo "Cleaned."

## Remove C++ build artifacts and the compiled extension
clean-engine:
	rm -rf $(BUILD_DIR) python/bitsmith_cpp*.so
	@echo "Engine build artifacts removed."
