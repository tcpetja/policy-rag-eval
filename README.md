# policy-rag-eval

Enterprise-ready Retrieval-Augmented Generation (RAG) and evaluation system for South African regulatory compliance (**POPIA Act No. 4 of 2013**, **BCEA Act No. 75 of 1997**) and internal security policies, built with **Supabase Postgres (`pgvector` + FTS + Reciprocal Rank Fusion)**, **SQL-level RBAC**, and an **OpenAI-compatible LLM/embedding client**.

## Architecture Roadmap

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1** | Supabase hybrid search (`pgvector` HNSW + GIN FTS + RRF), SQL-level RBAC, reproducible corpus downloader, idempotent ingestion pipeline, CI & ADR-001 | In Progress |
| **Phase 2** | Retrieval & generation API (FastAPI), grounded citations, role-scoped access enforcement, structured error handling | Planned |
| **Phase 3** | Automated RAG evaluation harness (faithfulness, context recall/precision, RBAC leakage tests, regression gating) | Planned |
| **Phase 4** | Production observability, AI Gateway / model routing, and interactive evaluation dashboard | Planned |

## Repository Structure

```text
policy-rag-eval/
├── .github/
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── workflows/ci.yml
├── backend/
│   ├── app/                  # Settings, OpenAI-compatible client, ingestion pipeline
│   ├── tests/                # Unit tests (mocked for secret-free CI)
│   ├── pyproject.toml        # Ruff & Pytest configuration
│   └── requirements.txt
├── data/raw/                 # Downloaded SA legislation PDFs (gitignored) & synthetic policies
├── docs/adr/                 # Architecture Decision Records
├── scripts/                  # Reproducible operational scripts
├── supabase/migrations/      # Versioned SQL migrations
└── Makefile
```

## Quickstart

```bash
# 1. Copy environment template and set your API keys
cp .env.example .env

# 2. Install backend dependencies
pip install -r backend/requirements.txt

# 3. Download official SA legislation PDFs
make download-corpus

# 4. Run idempotent ingestion into Supabase
make ingest

# 5. Lint and run unit tests
make lint
make test
```

## Engineering Standards

- **GitHub Flow**: Protected `main`; feature branches merged via PRs referencing GitHub Issues (`Closes #<id>`).
- **Conventional Commits**: Atomic commits (`chore:`, `ci:`, `feat(scope):`, `fix(scope):`, `test(scope):`, `docs(adr):`).
- **Security & Hygiene**: Strict Pydantic v2 validation, SQL-enforced RBAC, no secrets or large PDF binaries committed to git.
