"""Swappable retrieval pipeline with SQL-level RBAC and FlashRank ONNX reranking."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from app.config import Settings

logger = logging.getLogger(__name__)


class RetrievalMode(StrEnum):
    """Supported retrieval execution strategies."""

    VECTOR = "vector"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class UserRole(StrEnum):
    """Allowlisted caller RBAC roles mapped strictly to SQL access tiers."""

    PUBLIC = "public"
    INTERNAL = "internal"


ROLE_ACCESS_MAP: dict[UserRole, tuple[str, ...]] = {
    UserRole.PUBLIC: ("public",),
    UserRole.INTERNAL: ("public", "internal"),
}


def parse_user_role(raw_role: str | None) -> UserRole:
    """Strictly parse an incoming X-User-Role header value against the allowlist.

    Omitted headers default to ``UserRole.PUBLIC``. Any unrecognized or empty string
    raises ``ValueError`` so raw caller input is never forwarded to SQL.
    """
    if raw_role is None:
        return UserRole.PUBLIC

    normalized = raw_role.strip().lower()
    if normalized == UserRole.PUBLIC.value:
        return UserRole.PUBLIC
    if normalized == UserRole.INTERNAL.value:
        return UserRole.INTERNAL

    raise ValueError(
        f"Invalid X-User-Role header {raw_role!r}. Allowed values are 'public' or 'internal'."
    )


def resolve_allowed_roles(role: UserRole) -> list[str]:
    """Map a validated UserRole enum to its strictly allowlisted SQL access_level list."""
    if role not in ROLE_ACCESS_MAP:
        raise ValueError(f"Unsupported user role: {role!r}")
    return list(ROLE_ACCESS_MAP[role])


class RetrievedChunk(BaseModel):
    """Normalized chunk returned from Supabase retrieval and optional cross-encoder reranking."""

    chunk_id: str
    document_id: str
    document_title: str
    source_file: str
    chunk_index: int = Field(ge=0)
    section_ref: str | None = None
    content: str
    access_level: Literal["public", "internal"]
    metadata: dict[str, Any] = Field(default_factory=dict)
    retrieval_score: float
    semantic_similarity: float | None = None
    fts_rank: float | None = None
    rerank_score: float | None = None


class RetrievalResult(BaseModel):
    """Output of a retrieval execution with separate retrieval and rerank latencies."""

    chunks: list[RetrievedChunk]
    mode: RetrievalMode
    role: UserRole
    allowed_roles: list[str]
    reranker_applied: bool
    retrieval_ms: float = Field(ge=0.0)
    rerank_ms: float = Field(ge=0.0)


class DocumentSummary(BaseModel):
    """Authorized document metadata returned by GET /api/documents."""

    id: str
    title: str
    source_file: str
    access_level: Literal["public", "internal"]
    created_at: str | None = None


class QueryEmbedder(Protocol):
    """Protocol for single-query embedding generation."""

    def embed_text(self, text: str) -> list[float]: ...


class RetrievalStore(Protocol):
    """Protocol for Supabase vector/hybrid RPCs and document registry queries."""

    def vector_search(
        self,
        query_embedding: Sequence[float],
        *,
        match_count: int,
        allowed_roles: Sequence[str],
    ) -> list[dict[str, Any]]: ...

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: Sequence[float],
        *,
        match_count: int,
        allowed_roles: Sequence[str],
        full_text_weight: float,
        semantic_weight: float,
        rrf_k: int,
    ) -> list[dict[str, Any]]: ...

    def list_documents(self, *, allowed_roles: Sequence[str]) -> list[dict[str, Any]]: ...

    def ping(self) -> bool: ...


class CrossEncoderReranker(Protocol):
    """Protocol for second-stage cross-encoder rerankers."""

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]: ...


class SupabaseRetrievalStore:
    """Supabase PostgREST-backed retrieval store calling SQL-RBAC RPCs."""

    def __init__(
        self,
        url: str,
        service_role_key: str,
        *,
        publishable_key: str | None = None,
    ) -> None:
        from supabase import create_client

        cleaned_pub = (publishable_key or "").strip()
        if cleaned_pub:
            self._client = create_client(url, cleaned_pub)
            self._client.postgrest.auth(service_role_key)
        else:
            self._client = create_client(url, service_role_key)

    def vector_search(
        self,
        query_embedding: Sequence[float],
        *,
        match_count: int,
        allowed_roles: Sequence[str],
    ) -> list[dict[str, Any]]:
        response = self._client.rpc(
            "vector_search",
            {
                "query_embedding": list(query_embedding),
                "match_count": int(match_count),
                "allowed_roles": list(allowed_roles),
            },
        ).execute()
        return list(response.data or [])

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: Sequence[float],
        *,
        match_count: int,
        allowed_roles: Sequence[str],
        full_text_weight: float,
        semantic_weight: float,
        rrf_k: int,
    ) -> list[dict[str, Any]]:
        response = self._client.rpc(
            "hybrid_search",
            {
                "query_text": query_text,
                "query_embedding": list(query_embedding),
                "match_count": int(match_count),
                "allowed_roles": list(allowed_roles),
                "full_text_weight": float(full_text_weight),
                "semantic_weight": float(semantic_weight),
                "rrf_k": int(rrf_k),
            },
        ).execute()
        return list(response.data or [])

    def list_documents(self, *, allowed_roles: Sequence[str]) -> list[dict[str, Any]]:
        response = (
            self._client.table("documents")
            .select("id,title,source_file,access_level,created_at")
            .in_("access_level", list(allowed_roles))
            .order("created_at", desc=False)
            .execute()
        )
        return list(response.data or [])

    def ping(self) -> bool:
        try:
            self._client.table("documents").select("id").limit(1).execute()
            return True
        except Exception:
            logger.warning("Supabase connectivity health check failed.", exc_info=True)
            return False


class FlashRankReranker:
    """Lightweight CPU ONNX cross-encoder reranker backed by FlashRank."""

    def __init__(
        self,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        *,
        cache_dir: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._ranker: Any | None = None

    def _get_ranker(self) -> Any:
        if self._ranker is None:
            from flashrank import Ranker

            kwargs: dict[str, Any] = {"model_name": self._model_name}
            if self._cache_dir:
                kwargs["cache_dir"] = self._cache_dir
            logger.info("Initializing FlashRank ONNX model '%s'...", self._model_name)
            self._ranker = Ranker(**kwargs)
        return self._ranker

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not chunks or top_k <= 0:
            return []

        from flashrank import RerankRequest

        ranker = self._get_ranker()
        chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        passages = [
            {
                "id": chunk.chunk_id,
                "text": (
                    f"{chunk.document_title} | {chunk.section_ref}\n{chunk.content}"
                    if chunk.section_ref
                    else f"{chunk.document_title}\n{chunk.content}"
                ),
            }
            for chunk in chunks
        ]

        results = ranker.rerank(RerankRequest(query=query, passages=passages))
        ranked: list[RetrievedChunk] = []
        for item in results:
            chunk_id = str(item.get("id", ""))
            chunk = chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            score = float(item.get("score", 0.0))
            ranked.append(chunk.model_copy(update={"rerank_score": round(score, 6)}))

        ranked.sort(key=lambda item: item.rerank_score or 0.0, reverse=True)
        return ranked[:top_k]


def _row_to_retrieved_chunk(row: dict[str, Any], *, mode: RetrievalMode) -> RetrievedChunk:
    """Convert a Supabase RPC row dictionary into a typed RetrievedChunk."""
    if mode == RetrievalMode.VECTOR:
        similarity = float(row.get("similarity", 0.0))
        retrieval_score = similarity
        fts_rank = None
    else:
        similarity = float(row.get("semantic_similarity", 0.0))
        fts_rank = float(row.get("fts_rank", 0.0))
        retrieval_score = float(row.get("rrf_score", 0.0))

    raw_metadata = row.get("metadata")
    metadata = raw_metadata if isinstance(raw_metadata, dict) else {}

    return RetrievedChunk(
        chunk_id=str(row["id"]),
        document_id=str(row["document_id"]),
        document_title=str(row.get("document_title") or ""),
        source_file=str(row.get("source_file") or ""),
        chunk_index=int(row.get("chunk_index", 0)),
        section_ref=row.get("section_ref"),
        content=str(row.get("content") or ""),
        access_level=row["access_level"],
        metadata=metadata,
        retrieval_score=round(retrieval_score, 6),
        semantic_similarity=round(similarity, 6),
        fts_rank=round(fts_rank, 6) if fts_rank is not None else None,
        rerank_score=None,
    )


class RetrievalService:
    """Orchestrates vector, hybrid RRF, and two-stage hybrid + FlashRank retrieval."""

    def __init__(
        self,
        settings: Settings,
        *,
        store: RetrievalStore,
        embedder: QueryEmbedder,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._embedder = embedder
        self._reranker = reranker

    @property
    def reranker_enabled(self) -> bool:
        return bool(self._settings.enable_reranker and self._reranker is not None)

    def check_db_connected(self) -> bool:
        """Verify live database connectivity for /health."""
        return self._store.ping()

    def list_documents(self, role: UserRole) -> list[DocumentSummary]:
        """Return only documents permitted for the validated UserRole."""
        allowed_roles = resolve_allowed_roles(role)
        allowed_set = set(allowed_roles)
        rows = self._store.list_documents(allowed_roles=allowed_roles)
        documents: list[DocumentSummary] = []
        for row in rows:
            access_level = row.get("access_level")
            if access_level not in allowed_set:
                logger.error(
                    "RBAC defense-in-depth dropped document access_level=%s for role=%s",
                    access_level,
                    role.value,
                )
                continue
            created_at = str(row["created_at"]) if row.get("created_at") is not None else None
            documents.append(
                DocumentSummary(
                    id=str(row["id"]),
                    title=str(row["title"]),
                    source_file=str(row["source_file"]),
                    access_level=access_level,
                    created_at=created_at,
                )
            )
        return documents

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        role: UserRole = UserRole.PUBLIC,
        top_k: int = 5,
    ) -> RetrievalResult:
        """Execute retrieval in the requested mode and measure retrieval/rerank latencies."""
        allowed_roles = resolve_allowed_roles(role)
        allowed_set = set(allowed_roles)

        retrieval_start = time.perf_counter()
        query_embedding = self._embedder.embed_text(query)

        if mode == RetrievalMode.VECTOR:
            raw_rows = self._store.vector_search(
                query_embedding,
                match_count=top_k,
                allowed_roles=allowed_roles,
            )
        elif mode == RetrievalMode.HYBRID:
            raw_rows = self._store.hybrid_search(
                query,
                query_embedding,
                match_count=top_k,
                allowed_roles=allowed_roles,
                full_text_weight=self._settings.hybrid_full_text_weight,
                semantic_weight=self._settings.hybrid_semantic_weight,
                rrf_k=self._settings.hybrid_rrf_k,
            )
        else:
            candidate_pool = max(
                self._settings.rerank_min_candidates,
                top_k * self._settings.rerank_candidate_multiplier,
            )
            raw_rows = self._store.hybrid_search(
                query,
                query_embedding,
                match_count=candidate_pool,
                allowed_roles=allowed_roles,
                full_text_weight=self._settings.hybrid_full_text_weight,
                semantic_weight=self._settings.hybrid_semantic_weight,
                rrf_k=self._settings.hybrid_rrf_k,
            )

        retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000.0, 2)

        chunks: list[RetrievedChunk] = []
        for row in raw_rows:
            if row.get("access_level") not in allowed_set:
                logger.error(
                    "RBAC defense-in-depth dropped unauthorized chunk access_level=%s for role=%s",
                    row.get("access_level"),
                    role.value,
                )
                continue
            chunks.append(_row_to_retrieved_chunk(row, mode=mode))

        reranker_applied = False
        rerank_ms = 0.0

        if mode == RetrievalMode.HYBRID_RERANK:
            if self._settings.enable_reranker and self._reranker is not None and chunks:
                rerank_start = time.perf_counter()
                try:
                    chunks = self._reranker.rerank(query, chunks, top_k=top_k)
                    reranker_applied = True
                except Exception:
                    logger.warning(
                        "FlashRank reranker failed; degrading gracefully to hybrid RRF ranking.",
                        exc_info=True,
                    )
                    chunks = chunks[:top_k]
                    reranker_applied = False
                rerank_ms = round((time.perf_counter() - rerank_start) * 1000.0, 2)
            else:
                chunks = chunks[:top_k]

        return RetrievalResult(
            chunks=chunks,
            mode=mode,
            role=role,
            allowed_roles=allowed_roles,
            reranker_applied=reranker_applied,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
        )
