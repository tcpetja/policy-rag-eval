"""Pydantic v2 HTTP request and response schemas for the FastAPI RAG API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.guardrails import RefusalReason
from app.retrieval import RetrievalMode, UserRole


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok", "degraded"]
    llm_model: str
    embedding_model: str
    reranker_enabled: bool
    db_connected: bool


class DocumentItem(BaseModel):
    """Single authorized document record returned by GET /api/documents."""

    id: str
    title: str
    source_file: str
    access_level: Literal["public", "internal"]
    created_at: str | None = None


class DocumentsResponse(BaseModel):
    """Response payload for GET /api/documents."""

    role: UserRole
    count: int = Field(ge=0)
    documents: list[DocumentItem] = Field(default_factory=list)


class QueryRequest(BaseModel):
    """Request body for POST /api/query."""

    query: str = Field(min_length=1, max_length=4000, description="User compliance question.")
    mode: RetrievalMode = Field(
        default=RetrievalMode.HYBRID_RERANK,
        description="Retrieval mode: vector, hybrid, or hybrid_rerank.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of chunks to retrieve and pass to generation.",
    )

    @field_validator("query")
    @classmethod
    def validate_non_blank_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank.")
        return stripped


class CitationResponse(BaseModel):
    """Grounded citation metadata included in POST /api/query responses."""

    chunk_id: str
    document_title: str
    source_file: str
    section_ref: str | None = None
    access_level: Literal["public", "internal"]
    snippet: str
    retrieval_score: float
    rerank_score: float | None = None


class TelemetryResponse(BaseModel):
    """Execution latency, guardrail, and token-usage telemetry for POST /api/query."""

    mode: RetrievalMode
    role: UserRole
    reranker_applied: bool
    pii_redacted: bool
    retrieval_ms: float = Field(ge=0.0)
    rerank_ms: float = Field(ge=0.0)
    generation_ms: float = Field(ge=0.0)
    total_ms: float = Field(ge=0.0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


class QueryResponse(BaseModel):
    """Response payload for POST /api/query."""

    request_id: str
    answer: str
    refused: bool
    refusal_reason: RefusalReason | None = None
    citations: list[CitationResponse] = Field(default_factory=list)
    telemetry: TelemetryResponse


class ErrorResponse(BaseModel):
    """Standardized safe JSON error payload (never leaks tracebacks or secrets)."""

    request_id: str
    error: str
    detail: str
