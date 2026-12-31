.PHONY: lint format test download-corpus ingest run-api run-ui sync-benchmarks eval-smoke eval-all eval-compare eval-gate

PYTHON ?= python3

lint:
	ruff check --config backend/pyproject.toml .
	ruff format --config backend/pyproject.toml --check .

format:
	ruff format --config backend/pyproject.toml .
	ruff check --config backend/pyproject.toml --fix .

test:
	PYTHONPATH=backend:. $(PYTHON) -m pytest -c backend/pyproject.toml backend/tests/

download-corpus:
	$(PYTHON) scripts/download_corpus.py

ingest:
	PYTHONPATH=backend $(PYTHON) -m app.ingest

run-api:
	uvicorn app.main:app --app-dir backend --reload

run-ui:
	npm --prefix frontend run dev

sync-benchmarks:
	$(PYTHON) scripts/sync_benchmarks.py

eval-smoke:
	PYTHONPATH=backend:. $(PYTHON) evals/run_eval.py --mode hybrid_rerank --experiment-name smoke --limit 10

eval-all:
	PYTHONPATH=backend:. $(PYTHON) evals/run_eval.py --mode vector --experiment-name vector
	PYTHONPATH=backend:. $(PYTHON) evals/run_eval.py --mode hybrid --experiment-name hybrid
	PYTHONPATH=backend:. $(PYTHON) evals/run_eval.py --mode hybrid_rerank --experiment-name hybrid_rerank

eval-compare:
	PYTHONPATH=backend:. $(PYTHON) evals/compare_runs.py --write-markdown evals/experiments/benchmark_table.md

eval-gate:
	PYTHONPATH=backend:. $(PYTHON) evals/check_gate.py --experiment hybrid_rerank
