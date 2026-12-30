# ADR-001: Supabase Postgres Hybrid Search (`pgvector` + FTS + RRF), 768-Dim Normalized Embeddings, and SQL-Level RBAC

- **Status:** Accepted
- **Date:** 2026-12-30
- **Decision Makers:** Senior Forward Deployed AI Engineer (`policy-rag-eval`)

## Context

`policy-rag-eval` retrieves answers across two distinct document classes:
1. **Public statutory legislation** (South Africa's POPIA Act No. 4 of 2013 and BCEA Act No. 75 of 1997), which contain exact legal identifiers (`Section 72`, `Section 22`, `Chapter 3`, statutory day counts) where pure semantic search can miss exact section citations.
2. **Confidential internal policies** (`internal_security_policy.md`), which must NEVER leak to unprivileged callers (`allowed_roles = ['public']`).

We needed a storage and retrieval architecture that guarantees zero data leakage across access tiers, combines lexical precision with semantic recall, minimizes operational infrastructure sprawl, and supports reproducible ingestion.

## Decision

We selected **Supabase Postgres** as the unified relational, full-text, and vector database with the following design choices:

### 1. Unified Postgres Hybrid Search (GIN + HNSW + Reciprocal Rank Fusion)
- Store parent metadata in `public.documents` and chunk payloads in `public.document_chunks` with:
  - A stored generated `tsvector` column (`fts`) indexed via **GIN** for exact statutory term and section matching.
  - A `vector(768)` column indexed via **HNSW (`vector_cosine_ops`)** for low-latency approximate nearest-neighbor semantic search.
- Combine lexical and vector candidates inside PostgreSQL using **Reciprocal Rank Fusion (RRF)** (`rrf_k = 50`, configurable `full_text_weight` and `semantic_weight`) in the `public.hybrid_search` RPC.
- **Why not a standalone vector database (Pinecone, Qdrant, Weaviate)?**
  - A single ACID-compliant Postgres store eliminates dual-write consistency bugs between document metadata, SHA-256 ingestion checksums, and chunk vectors (`ON DELETE CASCADE` keeps deletion atomic for POPIA DSAR compliance).
  - RRF executes close to the data in a single round trip without shipping oversized candidate pools to application memory.

### 2. 768-Dimensional L2-Normalized Matryoshka Embeddings
- Use `gemini-embedding-001` via an OpenAI-compatible SDK with `dimensions = 768` (Matryoshka truncation) and perform **explicit L2 normalization in Python** before persisting vectors.
- **Why 768 dims instead of 3072 dims?**
  - Cuts vector storage, HNSW index memory footprint, and query latency by ~4x while retaining nearly full retrieval accuracy on legal/policy benchmarks.
  - Truncated Matryoshka embeddings are not unit-normalized by default; L2 normalization restores exact unit-sphere geometry for `vector_cosine_ops`.

### 3. Database-Enforced SQL-Level RBAC + Row Level Security
- Tag both `documents` and `document_chunks` with a constrained `access_level IN ('public', 'internal')` column backed by a B-tree index.
- Enforce `dc.access_level = ANY(allowed_roles)` **inside both CTE branches** of `hybrid_search` and inside `vector_search` BEFORE ranking, fusing, or limiting rows.
- Enable PostgreSQL Row Level Security (RLS) on both tables (`anon`/`authenticated` restricted to `access_level = 'public'`) and define RPCs as `SECURITY INVOKER` with a pinned `search_path`.
- **Why not application-side post-filtering?**
  - Post-filtering top-K results in Python causes two enterprise failure modes: (1) **security bypass risk** if any caller forgets the filter, and (2) **top-K starvation**, where unauthorized internal chunks consume the top-K slots and leave a `public` user with empty or degraded results after filtering.

## Consequences

### Positive
- Zero cross-tier leakage enforced at the SQL layer (verifiable directly via SQL and automated evals).
- Strong recall on both exact statutory citations ("Section 72", "Section 22") and paraphrased compliance questions.
- Simple local-to-production operations: one SQL migration file (`supabase/migrations/001_hybrid_search_rbac.sql`) reproduces the entire retrieval engine.

### Trade-offs & Mitigations
- **HNSW pre-filtering selectivity:** When `allowed_roles` filters out a large fraction of rows in future multi-tenant expansions, HNSW `ef_search` may need tuning or iterative scans (`pgvector >= 0.8` `hnsw.iterative_scan`). For two coarse roles (`public`, `internal`) with a B-tree index on `access_level`, current selectivity is high and query latency remains sub-10ms.
- **Embedding model changes:** Switching embedding models requires re-indexing; the SHA-256 `checksum` column and modular `OpenAICompatibleClient` make clean re-ingestion straightforward.
