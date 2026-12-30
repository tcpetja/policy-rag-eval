-- Migration: 001_hybrid_search_rbac.sql
-- Purpose: Enable pgvector, create documents & document_chunks tables with FTS + HNSW + RBAC indexes,
--          enforce Row Level Security, and define SQL-level RBAC vector_search and hybrid_search (RRF) RPCs.

-- 1. Enable pgvector extension in the dedicated extensions schema
create extension if not exists vector with schema extensions;

-- 2. Parent documents registry (tracks source files, access level, and SHA-256 idempotency checksum)
create table if not exists public.documents (
    id uuid primary key default gen_random_uuid(),
    title text not null,
    source_file text not null,
    access_level text not null check (access_level in ('public', 'internal')),
    checksum text not null unique,
    created_at timestamptz not null default now()
);

create index if not exists documents_access_level_idx
    on public.documents (access_level);

-- 3. Chunked corpus table with generated tsvector (FTS) and 768-dim normalized pgvector embeddings
create table if not exists public.document_chunks (
    id uuid primary key default gen_random_uuid(),
    document_id uuid not null references public.documents (id) on delete cascade,
    chunk_index integer not null check (chunk_index >= 0),
    section_ref text,
    content text not null,
    access_level text not null check (access_level in ('public', 'internal')),
    fts tsvector generated always as (
        to_tsvector('english', coalesce(section_ref, '') || ' ' || content)
    ) stored,
    embedding extensions.vector(768) not null,
    metadata jsonb not null default '{}'::jsonb,
    constraint document_chunks_doc_chunk_unique unique (document_id, chunk_index)
);

-- Required indexes for hybrid search, RBAC filtering, and foreign-key cascades
create index if not exists document_chunks_document_id_idx
    on public.document_chunks (document_id);

create index if not exists document_chunks_access_level_idx
    on public.document_chunks (access_level);

create index if not exists document_chunks_fts_idx
    on public.document_chunks using gin (fts);

create index if not exists document_chunks_embedding_hnsw_idx
    on public.document_chunks using hnsw (embedding extensions.vector_cosine_ops)
    with (m = 16, ef_construction = 64);

-- 4. Row Level Security (defense in depth on exposed public schema)
alter table public.documents enable row level security;
alter table public.document_chunks enable row level security;

drop policy if exists "public_documents_read_only" on public.documents;
create policy "public_documents_read_only"
    on public.documents
    for select
    to anon, authenticated
    using (access_level = 'public');

drop policy if exists "public_document_chunks_read_only" on public.document_chunks;
create policy "public_document_chunks_read_only"
    on public.document_chunks
    for select
    to anon, authenticated
    using (access_level = 'public');

-- 5. Pure semantic search RPC with SQL-level RBAC enforcement BEFORE ranking/limiting
create or replace function public.vector_search(
    query_embedding extensions.vector(768),
    match_count int default 10,
    allowed_roles text[] default array['public']::text[]
)
returns table (
    id uuid,
    document_id uuid,
    document_title text,
    source_file text,
    chunk_index integer,
    section_ref text,
    content text,
    access_level text,
    metadata jsonb,
    similarity double precision
)
language sql
stable
security invoker
set search_path = public, extensions
as $$
    select
        dc.id,
        dc.document_id,
        d.title as document_title,
        d.source_file,
        dc.chunk_index,
        dc.section_ref,
        dc.content,
        dc.access_level,
        dc.metadata,
        (1.0 - (dc.embedding <=> query_embedding))::double precision as similarity
    from public.document_chunks dc
    inner join public.documents d
        on d.id = dc.document_id
    where dc.access_level = any(allowed_roles)
      and d.access_level = any(allowed_roles)
    order by dc.embedding <=> query_embedding asc
    limit least(greatest(coalesce(match_count, 10), 1), 100);
$$;

-- 6. Hybrid search RPC combining Postgres FTS (GIN) + pgvector cosine (HNSW) via Reciprocal Rank Fusion (RRF)
--    SQL-level RBAC (`access_level = ANY(allowed_roles)`) is enforced in BOTH candidate branches BEFORE fusion.
create or replace function public.hybrid_search(
    query_text text,
    query_embedding extensions.vector(768),
    match_count int default 10,
    allowed_roles text[] default array['public']::text[],
    full_text_weight double precision default 1.0,
    semantic_weight double precision default 1.0,
    rrf_k int default 50
)
returns table (
    id uuid,
    document_id uuid,
    document_title text,
    source_file text,
    chunk_index integer,
    section_ref text,
    content text,
    access_level text,
    metadata jsonb,
    fts_rank double precision,
    semantic_similarity double precision,
    rrf_score double precision
)
language sql
stable
security invoker
set search_path = public, extensions
as $$
    with params as (
        select
            least(greatest(coalesce(match_count, 10), 1), 100) as safe_limit,
            greatest(coalesce(rrf_k, 50), 1) as safe_k,
            case
                when nullif(btrim(coalesce(query_text, '')), '') is null then null::tsquery
                else websearch_to_tsquery('english', query_text)
            end as ts_query
    ),
    full_text as (
        select
            dc.id,
            ts_rank_cd(dc.fts, p.ts_query)::double precision as fts_score,
            row_number() over (
                order by ts_rank_cd(dc.fts, p.ts_query) desc, dc.chunk_index asc
            ) as rank_ix
        from public.document_chunks dc
        cross join params p
        where p.ts_query is not null
          and dc.access_level = any(allowed_roles)
          and dc.fts @@ p.ts_query
        order by rank_ix asc
        limit (select least(safe_limit * 3, 200) from params)
    ),
    semantic as (
        select
            dc.id,
            (1.0 - (dc.embedding <=> query_embedding))::double precision as sem_score,
            row_number() over (
                order by dc.embedding <=> query_embedding asc
            ) as rank_ix
        from public.document_chunks dc
        where dc.access_level = any(allowed_roles)
        order by dc.embedding <=> query_embedding asc
        limit (select least(safe_limit * 3, 200) from params)
    ),
    fused as (
        select
            coalesce(ft.id, sem.id) as id,
            coalesce(ft.fts_score, 0.0) as fts_rank,
            coalesce(sem.sem_score, 0.0) as semantic_similarity,
            (
                coalesce(full_text_weight / ((select safe_k from params) + ft.rank_ix), 0.0)
                + coalesce(semantic_weight / ((select safe_k from params) + sem.rank_ix), 0.0)
            )::double precision as rrf_score
        from full_text ft
        full outer join semantic sem
            on ft.id = sem.id
    )
    select
        dc.id,
        dc.document_id,
        d.title as document_title,
        d.source_file,
        dc.chunk_index,
        dc.section_ref,
        dc.content,
        dc.access_level,
        dc.metadata,
        f.fts_rank,
        f.semantic_similarity,
        f.rrf_score
    from fused f
    inner join public.document_chunks dc
        on dc.id = f.id
    inner join public.documents d
        on d.id = dc.document_id
    where dc.access_level = any(allowed_roles)
      and d.access_level = any(allowed_roles)
    order by f.rrf_score desc, f.semantic_similarity desc
    limit (select safe_limit from params);
$$;
