PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: install test lint run eval

install:
	test -d $(VENV) || $(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[dev]"

test:
	$(BIN)/pytest --cov --cov-report=term-missing

lint:
	$(BIN)/ruff check src tests evals
	$(BIN)/ruff format --check src tests evals

run:
	$(BIN)/uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

eval:
	$(BIN)/python -m evals.run_eval --mode stub --output results/stub-baseline.json
