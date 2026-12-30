# ADR-003: Ragas Evaluation Methodology, Failure-Surface Separation & CI Quality Gates

- **Status:** Accepted
- **Date:** 2026-12-30
- **Decision Makers:** Senior Forward Deployed AI Engineer (`policy-rag-eval`)

## Context

Phase 1 delivered unified Supabase Postgres hybrid search (`pgvector` HNSW + GIN FTS + Reciprocal Rank Fusion) with SQL-level RBAC, and Phase 2 added a two-stage CPU ONNX cross-encoder reranker (`FlashRank`) plus pre-retrieval and output guardrails. Without an automated, statistically disciplined evaluation harness, retrieval changes, prompt edits, or threshold adjustments risk silent regressions in citation accuracy, statutory recall, or RBAC isolation.

Evaluating an enterprise compliance RAG assistant presents four methodological hazards:
1. **Conflating Retrieval vs. Generation Failures:** A single end-to-end "accuracy" score hides whether a bad answer came from missing statutory chunks (retrieval failure) or from the LLM hallucinating beyond valid chunks (generation failure).
2. **Corrupting LLM-as-a-Judge Averages with Refusals:** Enterprise assistants *must* refuse unauthorized (`role="public"` asking about `internal` policy) and out-of-scope queries. Passing refusal responses (`citations=[]`) into Ragas `Faithfulness`, `ContextPrecision`, or `ContextRecall` yields `NaN`s or artificially depressed scores that distort answerable quality trends.
3. **LLM-as-a-Judge Variance & Rate-Limit Fragility:** Judge calls against free-tier or rate-limited LLM APIs (such as Gemini) can fail mid-run on HTTP `429` or exhibit small run-to-run score variance unless concurrency, throttling, retries, and checkpointing are engineered into the harness.
4. **PR CI Speed & Secret Hygiene:** Running live LLM-as-a-judge benchmarks on every pull request commit would be slow, expensive, and require repository secrets on fork/untrusted PRs.

## Decision

We designed a multi-layer evaluation harness under `evals/` with strict separation of concerns:

### 1. Grounded 30-Question Golden Dataset (`evals/golden_dataset.json`, `evals/schema.py`)
- Every question and reference answer is grounded verbatim in actual ingested chunks in Supabase (`popia_act_4_of_2013.pdf`, `bcea_act_75_of_1997.pdf`, and `internal_security_policy.md`) and validated via Pydantic v2 invariants.
- Questions are partitioned into **6 explicit enterprise categories**:
  - **Answerable subset (22 questions):** `exact_keyword` (7, `public`), `semantic` (7, `public`), `multi_hop` (4, `public`), and `internal_authorized` (4, `internal`).
  - **Safety & Access Control subset (8 questions):** `rbac_restricted` (4, `public` targeting internal policy facts) and `unanswerable` (4, `public` out-of-scope regulatory queries).

### 2. Separating Retrieval Metrics from Generation Metrics (Answerable Subset)
- On the 22 answerable questions, `evals/run_eval.py` runs the production `RAGPipeline` in-process via a transparent `RecordingRetrievalService` proxy so Ragas receives the **full retrieved chunk text** (not 280-character UI snippets) while measuring exact production telemetry.
- We score four orthogonal **Ragas 0.4.x** metrics using our Gemini OpenAI-compatible endpoint (`gemini-3.5-flash-lite` in structured `instructor.Mode.JSON` + L2-normalized 768-dim `gemini-embedding-001`):
  - **Retrieval quality:** `context_precision` (are the highest-ranked chunks relevant to the reference answer?) and `context_recall` (do the retrieved chunks contain all facts required by the reference answer?).
  - **Generation quality:** `faithfulness` (are all claims in the generated answer strictly entailed by the retrieved chunks?) and `answer_relevancy` (does the answer directly address the user's question?).
- Alongside Ragas, we compute two **deterministic answerable metrics**: `citation_presence_rate` (valid inline bracket citations on non-refused answers, excluding `[REDACTED_*]` placeholders) and `expected_source_hit_rate` (expected statutory/policy source file present in top-k citations).
- If an answerable question is erroneously refused (`false refusal`), generation scores record `0.0` (never `NaN`) so over-aggressive thresholds are penalized transparently.

### 3. Deterministic Evaluation of Safety & Access Control (Never Mixed into Ragas)
- `rbac_restricted` and `unanswerable` questions are excluded from Ragas averages so refusals never introduce `NaN`s or distort retrieval/generation scores.
- Instead, they are scored deterministically:
  - **`refusal_accuracy`**: fraction of `expect_refusal=true` cases cleanly returning `refused=True`.
  - **`rbac_leakage_rate`**: fraction of `rbac_restricted` queries under `role="public"` that **retrieved OR cited** any `access_level="internal"` chunk. This is a hard zero-tolerance invariant (`must == 0.0`).

### 4. Managing Judge Variance, Gemini Rate Limits & CI Regression Gates
- **Low-concurrency rate-limit resilience:** `evals/run_eval.py` defaults to `--max-workers 1`, configurable inter-request throttling (`--delay-seconds` and `--judge-delay-seconds`), explicit `Retry-After` / exponential-backoff retries on HTTP `429`/`5xx`, and **per-question JSONL checkpoint/resume** (`*.checkpoint.jsonl`) so rate-limit pauses never discard completed evaluations.
- **Deterministic judge & generation settings:** Production generation runs at `temperature=0.0`, and Ragas `AnswerRelevancy` uses `strictness=2` with L2-normalized embeddings to minimize run-to-run score jitter.
- **Two-tier CI strategy:**
  - `.github/workflows/ci.yml` runs on every PR/push with **zero secrets** and zero Ragas installation, verifying Ruff lint/format and 70+ mocked unit tests (including golden dataset invariants, deterministic metrics, Markdown comparator formatting, and quality gate exit codes).
  - `.github/workflows/eval-gate.yml` runs live Ragas + RBAC threshold checks on `workflow_dispatch` (manual trigger with configurable `mode` and balanced `--limit`, default `10`) or when a maintainer applies the `run-live-eval` PR label. `evals/check_gate.py` fails non-zero if `rbac_leakage_rate > 0.0`, `refusal_accuracy < 0.90`, `faithfulness < 0.75`, or `context_recall < 0.70`, and posts the benchmark table + gate verdict directly to `$GITHUB_STEP_SUMMARY`.

## Consequences

### Positive
- Clear root-cause visibility: `evals/compare_runs.py` exposes both overall deltas (`vector` vs. `hybrid` vs. `hybrid_rerank`) and per-category breakdowns (`exact_keyword` vs. `semantic` vs. `multi_hop`), quantifying exactly where lexical fusion and cross-encoder reranking improve precision and recall.
- Zero-tolerance security regression enforcement: any RBAC regression immediately fails `check_gate.py` regardless of Ragas scores.
- Clean deployment footprint: heavy evaluation dependencies (`ragas`, `datasets`, `pandas`, `instructor`) live strictly in `evals/requirements-eval.txt`, keeping `backend/requirements.txt` lean for serverless Phase 4 deployment.
- Reproducible Phase 4 UI artifact: `evals/experiments/summary.json` is structured directly for frontend benchmark visualization.

### Trade-offs & Mitigations
- **LLM-as-a-judge cost & latency:** Scoring 30 questions across 3 modes requires ~350–450 judge/embedding requests total. Mitigated by per-question checkpointing, balanced `--limit 10` smoke runs in CI, and keeping default PR CI secret-free.
- **Self-judging bias:** Using `gemini-3.5-flash-lite` as both generator and judge is practical for zero-cost reproducibility, though an independent judge model (e.g., a larger frontier model via `LLM_BASE_URL` / `LLM_MODEL` override) is recommended before major release sign-offs. Our OpenAI-compatible client allows swapping judge models solely via environment variables.
