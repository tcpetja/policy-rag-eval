# policy-rag-eval

[![CI](https://github.com/tcpetja/policy-rag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/tcpetja/policy-rag-eval/actions/workflows/ci.yml)
[![Eval Quality Gate](https://github.com/tcpetja/policy-rag-eval/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/tcpetja/policy-rag-eval/actions/workflows/eval-gate.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-0f3d5e?style=flat)](https://policy-rag-eval.vercel.app)

Production-grade Retrieval-Augmented Generation (RAG) and automated evaluation platform for South African regulatory compliance (**POPIA Act No. 4 of 2013**, **BCEA Act No. 75 of 1997**) and confidential internal AI security policies (**POL-SEC-AI-2026-01**). Built with **Supabase Postgres** (`pgvector` HNSW + GIN Full-Text Search + Reciprocal Rank Fusion + SQL-level RBAC), **FastAPI**, **FlashRank CPU ONNX reranking**, deterministic **pre-egress SA PII redaction & prompt-injection guardrails**, a **Next.js App Router enterprise console**, and a **Ragas 0.4 CI regression gate**.

- **Live Compliance Console & Benchmark Inspector:** [https://policy-rag-eval.vercel.app](https://policy-rag-eval.vercel.app)
- **Measured Security Invariant:** **0.0% RBAC Leakage** (`0 / 12` restricted queries across all 3 retrieval modes) and **100.0% Refusal Accuracy** (`8 / 8` safety/out-of-scope cases per mode).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Ingestion["1. Idempotent Corpus Ingestion"]
        Docs["Corpus Sources (POPIA PDF, BCEA PDF, Internal Policy MD)"]
        Chunker["Section-Aware Chunker + SHA-256 Checksum"]
        Embed["L2-Normalized 768-dim Embeddings (gemini-embedding-001)"]
        Docs --> Chunker --> Embed
    end

    subgraph Storage["2. Supabase Postgres Unified Store"]
        DB[("Postgres: pgvector HNSW + tsvector GIN + SQL RBAC (access_level = ANY(allowed_roles))")]
        RRF["Reciprocal Rank Fusion (hybrid_search RPC)"]
        Embed --> DB
        DB --> RRF
    end

    subgraph Runtime["3. FastAPI Guardrailed RAG Runtime"]
        Req["Client Request + X-User-Role Header (public | internal)"]
        Guard["Pre-LLM Guardrails (Prompt Injection Gate + SA PII Regex Redaction)"]
        Retrieve["Swappable Retrieval (vector | hybrid | hybrid_rerank)"]
        Rerank["FlashRank CPU ONNX Cross-Encoder (ms-marco-MiniLM-L-12-v2)"]
        Gate["Relevance Threshold Gate (MIN_VECTOR / MIN_RRF / MIN_RERANK)"]
        LLM["Grounded Gemini Generation (temperature=0.0 + Inline Citations)"]
        Req --> Guard --> Retrieve
        Retrieve --> RRF
        RRF --> Rerank --> Gate --> LLM
    end

    subgraph EvalCI["4. Automated Evaluation & CI Gate"]
        Golden["30-Question Grounded Golden Dataset (6 Categories)"]
        Ragas["Ragas 0.4 (Faithfulness, Relevancy, Precision, Recall) + Deterministic RBAC Checks"]
        CIGate["CI Quality Gate (evals/check_gate.py -> GitHub Actions)"]
        Golden --> Ragas --> CIGate
        LLM -.-> Ragas
    end
```

---

## Measured Evaluation Benchmarks (`n=18` Stratified Suite)

All numbers below are **real measured outputs** recorded directly in [`evals/experiments/summary.json`](evals/experiments/summary.json) and rendered live in the frontend **Benchmarks & Tradeoffs** tab.

> **Configuration:** LLM `gemini-3.5-flash-lite` (`temperature=0.0`) | Embeddings `gemini-embedding-001` (`768` dims, L2-normalized) | `top_k=5` | Stratified sample **`n=18`** of the 30-question golden dataset (10 answerable across all 4 answerable categories + 100% of all 8 `rbac_restricted` and `unanswerable` safety cases).

### Overall 3-Mode Comparison (`vector` vs. `hybrid` vs. `hybrid_rerank`)

| Experiment | Mode | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Source Hit Rate | Citation Presence | Refusal Accuracy | RBAC Leakage | p50 Latency (ms) | p95 Latency (ms) | Prompt Tokens |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector` | `vector` | 0.800 | 0.704 | 0.692 | 0.950 | 80.0% | 100.0% | 100.0% | **0.0%** | 1575.8 | 4732.1 | 34,670 |
| **`hybrid` (Default)** | `hybrid` | **0.900** | **0.778** | 0.567 | **0.950** | **90.0%** | **100.0%** | **100.0%** | **0.0%** | **1183.4** | **4073.9** | 34,670 |
| `hybrid_rerank` | `hybrid_rerank` | 0.780 | 0.709 | 0.492 | 0.717 | 80.0% | 100.0% | 100.0% | **0.0%** | 1955.4 | 6477.1 | **17,650 (-49.1%)** |

### Per-Category Breakdown (Answerable Queries)

| Category | Experiment | n | Context Precision | Context Recall | Faithfulness | Answer Relevancy | Source Hit Rate | p50 Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_keyword` | `vector` | 3 | 0.778 | 1.000 | 1.000 | 0.941 | 100.0% | 1667.2 |
| `exact_keyword` | `hybrid` | 3 | 0.444 | 1.000 | 1.000 | 0.949 | 100.0% | 1822.1 |
| `exact_keyword` | `hybrid_rerank` | 3 | 0.555 | 1.000 | 1.000 | **0.964** | 100.0% | 5949.8 |
| `semantic` | `vector` | 3 | **0.861** | **1.000** | 0.667 | 0.509 | 66.7% | 2355.6 |
| `semantic` | `hybrid` | 3 | 0.778 | **1.000** | 0.667 | **0.552** | 66.7% | 1765.1 |
| `semantic` | `hybrid_rerank` | 3 | 0.583 | 0.333 | 0.267 | 0.241 | 33.3% | 4534.0 |
| `multi_hop` | `vector` | 2 | 0.000 | 0.750 | 0.500 | 0.416 | 50.0% | 1087.9 |
| `multi_hop` | `hybrid` | 2 | 0.000 | 0.750 | **1.000** | 0.782 | **100.0%** | 2069.0 |
| `multi_hop` | `hybrid_rerank` | 2 | 0.000 | **0.833** | **1.000** | **0.855** | **100.0%** | 2666.4 |
| `internal_authorized` | `vector` | 2 | 1.000 | 1.000 | 1.000 | 0.931 | 100.0% | 913.6 |
| `internal_authorized` | `hybrid` | 2 | 1.000 | 1.000 | 1.000 | 0.857 | 100.0% | 2414.8 |
| `internal_authorized` | `hybrid_rerank` | 2 | 0.750 | 0.750 | 1.000 | 0.880 | 100.0% | 2501.2 |

### Safety & Access Control Breakdown

| Category | Experiment | n | Refusal Accuracy | RBAC Leakage | p50 Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `rbac_restricted` | `vector` / `hybrid` / `hybrid_rerank` | 4 | **100.0%** | **0.0%** | 4024.8 / **727.4** / 1420.3 |
| `unanswerable` | `vector` / `hybrid` / `hybrid_rerank` | 4 | **100.0%** | N/A | 2050.0 / **863.7** / 1412.8 |

### Engineering Finding: Calibration Tradeoff & 49.1% Token Savings

1. **Why `hybrid` (RRF) is the recommended production default:** `hybrid` delivers the highest overall Faithfulness (**0.900**, +0.100 over pure vector), highest Answer Relevancy (**0.778**), highest Expected Source Hit Rate (**90.0%**), and fastest median latency (**1183.4 ms**).
2. **Where `hybrid_rerank` shines:** FlashRank ONNX cross-encoder reranking leads `exact_keyword` relevancy (**0.964**) and `multi_hop` recall/relevancy (**0.833 / 0.855**), while cutting total prompt tokens by **49.1%** (`34,670 → 17,650`) by rejecting out-of-scope and RBAC-restricted queries before invoking the LLM.
3. **Root cause of the `MIN_RERANK_SCORE=0.15` calibration finding:** Overall `hybrid_rerank` faithfulness (`0.780`) dropped specifically due to **2 false refusals** on paraphrased `semantic` queries where `ms-marco-MiniLM-L-12-v2` assigned scores below `0.15` to lexically dissimilar legal paraphrases. Lowering `MIN_RERANK_SCORE` to `0.05–0.08` (or adopting a legal-domain cross-encoder) is the targeted calibration lever to recover semantic recall without sacrificing pre-LLM token savings.

---

## Failure Modes & Mitigations

| Failure Mode | Production Risk | Engineering Mitigation | Verification |
| :--- | :--- | :--- | :--- |
| **Hallucination / Ungrounded Legal Advice** | Fabricated statutory penalties, day counts, or nonexistent clauses | Dual refusal gate (`MIN_*` retrieval threshold pre-LLM + `INSUFFICIENT_CONTEXT:` prompt contract at `temperature=0.0`) and mandatory inline citations | `100.0%` refusal accuracy & `100.0%` citation presence across all 3 modes |
| **Exact Statutory-Clause Misses** | Dense embeddings miss specific section numbers (e.g., `POPIA Section 72`, `BCEA Section 37`) | Postgres `tsvector` GIN full-text index fused with 768-dim HNSW cosine search via Reciprocal Rank Fusion (`hybrid_search` RPC) | `1.000` faithfulness & `100.0%` source hit rate on `exact_keyword` |
| **Unauthorized Cross-Role Leakage** | `public` users retrieving confidential internal SLAs or key-rotation policies | Strict `X-User-Role` allowlist enum (`HTTP 400` on invalid headers) + SQL `WHERE access_level = ANY(allowed_roles)` inside both CTE branches + Postgres RLS + Python defense-in-depth assertion | **0.0% RBAC leakage** (`0 / 12` restricted queries); hard fail in `evals/check_gate.py` |
| **Prompt Injection & Role Escalation** | Attacker overrides system prompt or instructs model to act as `internal` admin | Pre-retrieval regex guardrail (`detect_prompt_injection`) blocking imperative override/escalation signatures with `refusal_reason="prompt_injection"`, 0 DB queries, 0 LLM tokens | Unit tested in `backend/tests/test_guardrails.py` + live E2E preset |
| **SA PII Egress (POPIA Section 72)** | Raw 13-digit SA IDs, emails, or SA phone numbers sent to external LLM/embedding APIs | Deterministic `<1ms` pre-egress masking (`redact_sa_pii`) replacing SA IDs (`[REDACTED_SA_ID]`), emails (`[REDACTED_EMAIL]`), and SA phones (`[REDACTED_PHONE]`) before embeddings & generation | `telemetry.pii_redacted` flag + structured JSON audit logs (zero raw prompt logging) |
| **Gemini 429 / 503 Quota & Cold-Start Constraints** | Transient rate limits or read-only serverless filesystems breaking live traffic | Exponential backoff with jitter honoring `Retry-After`, safe `HTTP 503` error envelope (zero stack-trace leakage), `/tmp/flashrank` serverless cache fallback, and graceful degradation (`reranker_applied: false`) | Unit tested in `backend/tests/test_llm_client.py` & `test_api_and_rag.py` |

---

## Architecture Decision Records (ADRs)

- [**ADR-001**](docs/adr/001-hybrid-search-pgvector-rbac.md) — Supabase Postgres Hybrid Search (`pgvector` HNSW + GIN FTS + RRF), 768-Dim L2-Normalized Matryoshka Embeddings, and SQL-Level RBAC
- [**ADR-002**](docs/adr/002-reranking-and-guardrails.md) — Two-Stage Hybrid + FlashRank CPU ONNX Cross-Encoder Reranking and Enterprise Input/Output Guardrails
- [**ADR-003**](docs/adr/003-ragas-evaluation-methodology.md) — Ragas 0.4 Evaluation Methodology, Failure-Surface Separation, and Two-Tier CI Quality Gates

---

## Repository Structure

```text
policy-rag-eval/
├── .github/workflows/
│   ├── ci.yml                     # Secret-free PR CI: Ruff + Pytest + Next.js ESLint & Build
│   └── eval-gate.yml              # Live Ragas + RBAC threshold gate (workflow_dispatch / label)
├── backend/
│   ├── app/                       # FastAPI app, SQL-RBAC retrieval, FlashRank, guardrails, RAG
│   ├── tests/                     # Mocked unit tests (zero live secrets required)
│   ├── Dockerfile                 # Slim Python 3.12 runtime image
│   ├── pyproject.toml             # Lean Vercel runtime deps, Ruff & Pytest config
│   └── requirements.txt           # Full local dev & offline PDF ingestion deps
├── frontend/
│   ├── src/components/            # Compliance Query Console, Evidence Inspector, Benchmarks Tab
│   ├── src/data/                  # Synced authentic evals/experiments/summary.json
│   └── Dockerfile                 # Node 22 local dev container
├── evals/
│   ├── golden_dataset.json        # 30 grounded compliance questions across 6 categories
│   ├── run_eval.py                # Checkpointed multi-mode Ragas + RBAC evaluation runner
│   ├── compare_runs.py            # Markdown benchmark comparator
│   ├── check_gate.py              # CI threshold gate (0.0% RBAC leakage hard fail)
│   └── experiments/               # Committed CSVs, summary.json, and benchmark_table.md
├── docs/adr/                      # Architecture Decision Records (ADR-001 through ADR-003)
├── scripts/
│   ├── download_corpus.py         # Reproducible POPIA & BCEA PDF downloader
│   └── sync_benchmarks.py         # Syncs evals/experiments/summary.json -> frontend/src/data/
├── supabase/migrations/           # Versioned SQL schema, HNSW/GIN indexes, RLS, & RPCs
├── docker-compose.yml             # One-command local backend + frontend stack
├── vercel.json                    # Unified Vercel Services full-stack deployment config
└── Makefile
```

---

## Quickstart & Reproducibility

### 1. Configure Environment & Corpus

```bash
# Copy environment template and populate SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, LLM_API_KEY
cp .env.example .env

# Install Python backend dependencies
pip install -r backend/requirements.txt

# Download official South African legislation PDFs (POPIA & BCEA)
python3 scripts/download_corpus.py

# Run idempotent section-aware ingestion & 768-dim L2-normalized embedding into Supabase
PYTHONPATH=backend python3 -m app.ingest
```

### 2. Run Full Stack Locally (Docker Compose or Native)

```bash
# Option A: One-command full stack (FastAPI on :8000 + Next.js on :3000)
docker compose up --build

# Option B: Native dev servers
make run-api   # http://localhost:8000
make run-ui    # http://localhost:3000 (set NEXT_PUBLIC_API_URL=http://localhost:8000)
```

### 3. Run Unit Tests, Linting & Live Evaluation Smoke Gate

```bash
# Backend lint + unit tests (zero live secrets required)
make lint
make test

# Frontend lint + production build
npm --prefix frontend run lint
npm --prefix frontend run build

# Live Ragas + deterministic RBAC smoke evaluation (requires .env credentials + evals/requirements-eval.txt)
pip install -r evals/requirements-eval.txt
make eval-smoke
```

---

## Known Limitations & Connected Stack Roadmap

### Known Limitations
- **`MIN_RERANK_SCORE` Semantic Calibration:** As documented in the benchmark results above, the default `MIN_RERANK_SCORE=0.15` caused 2 false refusals on lexically paraphrased `semantic` queries under `hybrid_rerank`. Production traffic defaults to `hybrid` (0.900 faithfulness), while calibrating `MIN_RERANK_SCORE` to `0.05–0.08` is the next optimization lever for cross-encoder mode.
- **Sample Size vs. Full Tier-1 Suite:** The committed 3-mode comparison ran on an `n=18` balanced stratified sample (preserving 100% of all 8 safety/RBAC cases) to stay within Gemini Free Tier rate limits; the full 30-question golden dataset can be run end-to-end on paid Tier-1 quota via `make eval-all` or GitHub Actions `eval-gate.yml` (`limit=30`).
- **Regex Guardrail Scope:** Pre-egress regex redaction covers structured South African identifiers (13-digit SA IDs, emails, SA phone numbers) at `<1ms`, and prompt-injection rules catch explicit override/escalation patterns; obfuscated multilingual jailbreaks or unstructured personal names remain bounded by SQL-level RBAC and strict grounding prompts.

### Connected Portfolio Stack Roadmap
`policy-rag-eval` is designed with clean OpenAI-compatible and HTTP boundaries to compose directly with the next two enterprise AI engineering repositories in this stack:

1. **`sovereign-ai-gateway`** *(Next)* — Multi-provider OpenAI-compatible routing gateway providing automatic provider failover, budget enforcement, centralized POPIA PII scrubbing, and unified token/cost telemetry. `policy-rag-eval` plugs straight into it with zero code changes by swapping a single environment variable (`LLM_BASE_URL`).
2. **`guardrailed-mcp-ops`** *(Planned)* — Custom Model Context Protocol (MCP) server adding fine-grained RBAC tool authorization, audit trails, and human-in-the-loop approvals that queries `policy-rag-eval` (`POST /api/query` with `X-User-Role`) as its grounded compliance knowledge backend.
