# P1 (data, ingestion, viewhead, app) targets. Included from the root Makefile.
# Override PYTHON to point at the project venv, e.g. PYTHON=.venv/Scripts/python (Windows)
# or PYTHON=.venv/bin/python (POSIX). Python 3.11 is required.

.PHONY: p1-check-python p1-setup p1-test p1-verify p1-mocks p1-external

p1-check-python:
	$(PYTHON) -c "import sys; assert sys.version_info[:2] == (3, 11), f'Python 3.11 required, got {sys.version.split()[0]}'"

p1-setup: p1-check-python
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements/base.txt -r requirements/p1.txt
	$(PIP) install -e . --no-deps

# Every P1 test file (tests/test_p1_*.py) plus the shared core/contract tests P1 relies on.
P1_TESTS := $(sort $(wildcard tests/test_p1_*.py))

p1-test: p1-check-python
	$(PYTEST) $(P1_TESTS) tests/test_tbcore.py tests/test_contracts.py

# Regenerate the synthetic P1 contract mocks under mock/data/ (P1-03).
p1-mocks: p1-check-python
	$(PYTHON) -m p1_data.mocks --out mock

# Build the C02 external manifest from data/raw/{shenzhen,montgomery} (names and headers only).
p1-external: p1-check-python
	$(PYTHON) -m p1_data.external --raw-root data/raw

p1-verify: p1-check-python
	$(PYTHON) -c "import torch, torchxrayvision, pandas, pyarrow, pydicom, cv2; print('torch', torch.__version__, '| xrv', torchxrayvision.__version__, '| pandas', pandas.__version__, '| pyarrow', pyarrow.__version__)"
	$(PYTEST) tests/
