# ADR-002: Two-Stage Hybrid + CPU ONNX Cross-Encoder Reranking and Enterprise Input/Output Guardrails

- **Status:** Accepted
- **Date:** 2026-12-30
- **Decision Makers:** Senior Forward Deployed AI Engineer (`policy-rag-eval`)

## Context

Phase 1 established unified Supabase Postgres hybrid search (`pgvector` HNSW + GIN FTS + Reciprocal Rank Fusion) with SQL-level RBAC (`access_level = ANY(allowed_roles)`). Moving to a production RAG API in Phase 2 introduces four critical enterprise engineering requirements:

1. **Precision on Legal & Policy Queries:** Bi-encoder embeddings and RRF fusion excel at recall, but RRF scores are rank-based rather than calibrated semantic relevance probabilities. Top-K chunks from RRF alone can still place tangentially related statutory clauses above the exact answering clause, and cannot reliably distinguish an in-scope query from an out-of-scope query.
2. **Low-Cost, Serverless-Friendly Inference:** Hosted commercial rerank APIs add external vendor latency, recurring per-query costs, and an extra egress boundary for sensitive internal policy text. Meanwhile, GPU-backed PyTorch cross-encoders are heavy to deploy.
3. **POPIA Pre-Egress Data Minimization & Prompt-Injection Defense:** Transmitting unredacted South African Personal Information (13-digit SA ID numbers, email addresses, SA mobile/telephone numbers) to external foundation model endpoints violates POPIA Section 72 / internal data minimization controls. Similarly, untrusted user input must not be able to override grounding instructions or escalate `public` callers to `internal` policy access.
4. **Deterministic Anti-Hallucination Refusal:** Compliance assistants must refuse cleanly when authorized context is missing or irrelevant (e.g., a `public` caller asking about confidential `internal` SLAs or out-of-corpus topics), rather than fabricating plausible policy numbers.

## Decision

We implemented a defense-in-depth retrieval and guardrail architecture in `backend/app/retrieval.py`, `backend/app/guardrails.py`, `backend/app/rag.py`, and `backend/app/main.py`:

### 1. Two-Stage Retrieval: Hybrid RRF -> FlashRank CPU ONNX Cross-Encoder
- Support three swappable retrieval modes (`vector`, `hybrid`, `hybrid_rerank`) behind one typed `RetrievalService` interface so offline evaluation (Phase 3) can measure exact Recall/MRR/Faithfulness deltas across modes.
- In `hybrid_rerank` mode, retrieve an expanded candidate pool (`max(15, top_k * 3)`) from Supabase `hybrid_search` (already RBAC-filtered inside SQL), then rerank candidates down to `top_k` using **FlashRank** (`ms-marco-MiniLM-L-12-v2`, quantized CPU ONNX cross-encoder).
- **Why FlashRank CPU ONNX instead of Cohere Rerank or PyTorch SentenceTransformers?**
  - **Zero external data egress:** Internal policy chunks never leave the backend runtime during reranking.
  - **Sub-100ms CPU latency & tiny footprint:** Runs on standard CPU containers with no CUDA dependency and zero per-call rerank API cost.
  - **Graceful serverless degradation:** Controlled by `ENABLE_RERANKER=true|false` (with runtime fallback to RRF ordering if ONNX initialization fails) and surfaced explicitly via `telemetry.reranker_applied`.

### 2. Pre-Egress South African PII Regex Redaction
- Before calling either the embedding model or the chat completion LLM, `redact_sa_pii()` deterministically masks:
  - 13-digit South African ID numbers (compact and space/hyphen-grouped) -> `[REDACTED_SA_ID]`
  - Email addresses -> `[REDACTED_EMAIL]`
  - South African phone numbers (`+27...` and `0[6-8]...`) -> `[REDACTED_PHONE]`
- Redaction status is recorded in response telemetry (`pii_redacted: bool`) and structured JSON audit logs, while raw query text is never logged.
- **Why deterministic regex before an LLM-based PII scrubber?** Zero added latency (<1ms), zero chance of leaking raw PII to a third-party model just to redact it, and 100% deterministic auditability.

### 3. Pre-Retrieval Prompt-Injection & Role-Escalation Gate + Strict RBAC Header Allowlist
- `X-User-Role` is strictly validated against the `UserRole` enum allowlist (`public` -> `["public"]`, `internal` -> `["public", "internal"]`). Unknown or malformed header values fail fast with HTTP `400`; raw header strings are never interpolated or passed into SQL.
- `detect_prompt_injection()` inspects incoming queries for imperative instruction overrides, system-prompt extraction attempts, role-escalation directives (`act as an internal admin`), and RBAC bypass commands. Blocked queries immediately return `refused=True`, `refusal_reason="prompt_injection"`, `citations=[]`, with **zero retrieval and zero LLM calls**.
- Patterns target imperative override phrasing rather than bare security terminology so authorized `internal` users can still ask legitimate questions about incident SLAs for prompt-injection or RBAC exploits.

### 4. Dual-Layer Deterministic Output Refusal Gate & Grounded Generation
- **Layer 1 (Pre-LLM Threshold Gate):** `check_retrieval_threshold()` enforces mode-specific minimums (`MIN_VECTOR_SIMILARITY`, `MIN_RRF_SCORE`, `MIN_RERANK_SCORE`) and rejects empty retrievals with `refused=True`, `refusal_reason="insufficient_context"` before calling Gemini.
- **Layer 2 (Strict Grounding + Refusal Signal):** Calls Gemini (`LLM_MODEL`, default `gemini-3.5-flash-lite`) at `temperature=0.0` with explicit chunk provenance headers (`chunk_id`, `document_title`, `source_file`, `section_ref`). The system prompt mandates inline citations for every factual claim and instructs the model to emit the standardized `INSUFFICIENT_CONTEXT:` signal whenever authorized chunks do not answer the question—converting borderline cases (such as `public` queries targeting `internal` operational policies) into clean structured refusals with zero leaked citations.

## Consequences

### Positive
- Measurable precision improvement and calibrated relevance scoring in `hybrid_rerank` mode while keeping `vector` and `hybrid` modes selectable for A/B evaluation.
- Strong defense-in-depth: strict RBAC allowlisting + SQL filtering + Python defense-in-depth assertion + pre-LLM injection blocking + pre-egress SA PII masking + deterministic refusal gating.
- Full observability per request via `X-Request-ID`, structured JSON request logs, and separate `retrieval_ms`, `rerank_ms`, `generation_ms`, `total_ms`, `prompt_tokens`, and `completion_tokens` telemetry.

### Trade-offs & Mitigations
- **Cold-start ONNX model load:** First `hybrid_rerank` call downloads/loads the ~22MB FlashRank ONNX model. Mitigated by caching the model directory in persistent container storage and providing `ENABLE_RERANKER=false` for constrained serverless environments.
- **Regex PII & Injection limits:** Deterministic regex catches high-risk structured SA identifiers and explicit injection templates reliably at <1ms, though sophisticated obfuscated attacks or unstructured names are harder to detect via regex alone. Mitigated by SQL-level RBAC (making unauthorized data physically unreachable to the LLM regardless of prompt text) and strict grounding prompts.
