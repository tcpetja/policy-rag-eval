.PHONY: lint format test download-corpus ingest

PYTHON ?= python3

lint:
	ruff check --config backend/pyproject.toml .
	ruff format --config backend/pyproject.toml --check .

format:
	ruff format --config backend/pyproject.toml .
	ruff check --config backend/pyproject.toml --fix .

test:
	PYTHONPATH=backend $(PYTHON) -m pytest -c backend/pyproject.toml backend/tests/

download-corpus:
	$(PYTHON) scripts/download_corpus.py

ingest:
	PYTHONPATH=backend $(PYTHON) -m app.ingest
