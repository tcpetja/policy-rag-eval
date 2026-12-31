"""Production FastAPI application for policy-rag-eval."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import APIConnectionError, APIStatusError, RateLimitError

from app.config import Settings, get_settings
from app.llm_client import OpenAICompatibleClient
from app.rag import RAGPipeline
from app.retrieval import (
    FlashRankReranker,
    RetrievalService,
    SupabaseRetrievalStore,
    UserRole,
    parse_user_role,
)
from app.schemas import (
    CitationResponse,
    DocumentItem,
    DocumentsResponse,
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    TelemetryResponse,
)

logger = logging.getLogger("policy_rag_eval.api")

_REQUEST_ID_SAFE_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class UpstreamServiceError(RuntimeError):
    """Raised when a required external service (Supabase or LLM provider) is unavailable."""


class _ServiceContainer:
    """Lazy-initialized runtime dependencies so importing app.main requires zero live secrets."""

    def __init__(
        self,
        settings: Settings,
        *,
        retrieval_service: RetrievalService | None = None,
        rag_pipeline: RAGPipeline | None = None,
    ) -> None:
        self.settings = settings
        self._retrieval_service = retrieval_service
        self._rag_pipeline = rag_pipeline
        self._llm_client: OpenAICompatibleClient | None = None

    def _get_llm_client(self) -> OpenAICompatibleClient:
        if self._llm_client is None:
            try:
                self._llm_client = OpenAICompatibleClient(self.settings)
            except ValueError as exc:
                raise UpstreamServiceError("LLM provider configuration is incomplete.") from exc
        return self._llm_client

    def get_retrieval_service(self) -> RetrievalService:
        if self._retrieval_service is None:
            try:
                supabase_url, service_role_key = self.settings.require_supabase_credentials()
            except ValueError as exc:
                raise UpstreamServiceError("Database configuration is incomplete.") from exc

            store = SupabaseRetrievalStore(
                supabase_url,
                service_role_key,
                publishable_key=self.settings.supabase_publishable_key or None,
            )
            embedder = self._get_llm_client()
            reranker = (
                FlashRankReranker(
                    model_name=self.settings.reranker_model,
                    cache_dir=self.settings.resolve_reranker_cache_dir(),
                )
                if self.settings.enable_reranker
                else None
            )
            self._retrieval_service = RetrievalService(
                self.settings,
                store=store,
                embedder=embedder,
                reranker=reranker,
            )
        return self._retrieval_service

    def get_rag_pipeline(self) -> RAGPipeline:
        if self._rag_pipeline is None:
            retrieval_service = self.get_retrieval_service()
            llm_client = self._get_llm_client()
            self._rag_pipeline = RAGPipeline(
                self.settings,
                retrieval_service=retrieval_service,
                llm_client=llm_client,
            )
        return self._rag_pipeline

    def check_db_connected(self) -> bool:
        try:
            if self._retrieval_service is not None:
                return self._retrieval_service.check_db_connected()
            supabase_url, service_role_key = self.settings.require_supabase_credentials()
            store = SupabaseRetrievalStore(
                supabase_url,
                service_role_key,
                publishable_key=self.settings.supabase_publishable_key or None,
            )
            return store.ping()
        except Exception:
            return False


def _configure_logging(log_level: str) -> None:
    level = getattr(logging, log_level.upper(), logging.INFO)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=level, format="%(message)s")
    logger.setLevel(level)


def _resolve_request_id(request: Request) -> str:
    existing = getattr(request.state, "request_id", None)
    if isinstance(existing, str) and existing:
        return existing
    incoming = request.headers.get("X-Request-ID", "").strip()
    request_id = incoming if incoming and _REQUEST_ID_SAFE_RE.match(incoming) else uuid.uuid4().hex
    request.state.request_id = request_id
    return request_id


def _log_request_json(payload: dict[str, Any]) -> None:
    logger.info(json.dumps(payload, separators=(",", ":"), sort_keys=True))


def get_validated_user_role(
    x_user_role: Annotated[str | None, Header(alias="X-User-Role")] = None,
) -> UserRole:
    """FastAPI dependency enforcing the strict X-User-Role allowlist."""
    try:
        return parse_user_role(x_user_role)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


def create_app(
    settings: Settings | None = None,
    *,
    retrieval_service: RetrievalService | None = None,
    rag_pipeline: RAGPipeline | None = None,
) -> FastAPI:
    """Construct and configure the production FastAPI application."""
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    container = _ServiceContainer(
        cfg,
        retrieval_service=retrieval_service,
        rag_pipeline=rag_pipeline,
    )

    application = FastAPI(
        title="policy-rag-eval API",
        version="1.0.0",
        description=(
            "Enterprise RAG API with Supabase pgvector hybrid search, SQL-level RBAC, "
            "FlashRank ONNX cross-encoder reranking, and input/output guardrails."
        ),
    )
    application.state.settings = cfg
    application.state.container = container

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.get_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-User-Role", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )

    @application.middleware("http")
    async def request_context_and_json_logging(request: Request, call_next: Any) -> Any:
        request_id = _resolve_request_id(request)
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            _log_request_json(
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "event": "http_request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                }
            )
            raise

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event": "http_request",
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": status_code,
            "duration_ms": duration_ms,
        }
        audit_meta = getattr(request.state, "audit_meta", None)
        if isinstance(audit_meta, dict):
            log_entry.update(audit_meta)
        _log_request_json(log_entry)
        return response

    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        request_id = _resolve_request_id(request)
        error_code = (
            "bad_request"
            if exc.status_code == status.HTTP_400_BAD_REQUEST
            else "service_unavailable"
            if exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
            else "http_error"
        )
        body = ErrorResponse(
            request_id=request_id,
            error=error_code,
            detail=str(exc.detail),
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=body.model_dump(),
            headers={"X-Request-ID": request_id},
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        request_id = _resolve_request_id(request)
        errors = exc.errors()
        messages = [
            f"{'.'.join(str(part) for part in err.get('loc', ()))}: {err.get('msg', 'invalid')}"
            for err in errors
        ]
        body = ErrorResponse(
            request_id=request_id,
            error="validation_error",
            detail="; ".join(messages) if messages else "Request validation failed.",
        )
        return JSONResponse(
            status_code=422,
            content=body.model_dump(),
            headers={"X-Request-ID": request_id},
        )

    @application.exception_handler(UpstreamServiceError)
    @application.exception_handler(RateLimitError)
    @application.exception_handler(APIConnectionError)
    @application.exception_handler(APIStatusError)
    async def upstream_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = _resolve_request_id(request)
        logger.error(
            "Upstream dependency error (request_id=%s, type=%s).",
            request_id,
            type(exc).__name__,
        )
        body = ErrorResponse(
            request_id=request_id,
            error="service_unavailable",
            detail=(
                "A required upstream retrieval or language model service is currently unavailable."
            ),
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=body.model_dump(),
            headers={"X-Request-ID": request_id},
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = _resolve_request_id(request)
        logger.error(
            "Unhandled API error (request_id=%s, type=%s).",
            request_id,
            type(exc).__name__,
        )
        body = ErrorResponse(
            request_id=request_id,
            error="internal_server_error",
            detail="An unexpected internal error occurred.",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(),
            headers={"X-Request-ID": request_id},
        )

    @application.get("/health", response_model=HealthResponse, tags=["Health"])
    def health() -> HealthResponse:
        db_connected = container.check_db_connected()
        return HealthResponse(
            status="ok" if db_connected else "degraded",
            llm_model=cfg.llm_model,
            embedding_model=cfg.embedding_model,
            reranker_enabled=cfg.enable_reranker,
            db_connected=db_connected,
        )

    @application.get("/api/documents", response_model=DocumentsResponse, tags=["Documents"])
    def list_documents(
        request: Request,
        role: Annotated[UserRole, Depends(get_validated_user_role)],
    ) -> DocumentsResponse:
        service = container.get_retrieval_service()
        try:
            docs = service.list_documents(role)
        except (UpstreamServiceError, RateLimitError, APIConnectionError, APIStatusError):
            raise
        except Exception as exc:
            raise UpstreamServiceError("Failed to query authorized documents.") from exc

        request.state.audit_meta = {"role": role.value, "document_count": len(docs)}
        return DocumentsResponse(
            role=role,
            count=len(docs),
            documents=[DocumentItem(**doc.model_dump()) for doc in docs],
        )

    @application.post("/api/query", response_model=QueryResponse, tags=["RAG"])
    def query_policies(
        payload: QueryRequest,
        request: Request,
        role: Annotated[UserRole, Depends(get_validated_user_role)],
    ) -> QueryResponse:
        request_id = _resolve_request_id(request)
        pipeline = container.get_rag_pipeline()
        try:
            result = pipeline.answer(
                payload.query,
                mode=payload.mode,
                role=role,
                top_k=payload.top_k,
            )
        except (UpstreamServiceError, RateLimitError, APIConnectionError, APIStatusError):
            raise
        except Exception as exc:
            raise UpstreamServiceError("RAG retrieval or generation pipeline failed.") from exc
        request.state.audit_meta = {
            "role": role.value,
            "mode": payload.mode.value,
            "refused": result.refused,
            "refusal_reason": result.refusal_reason,
            "pii_redacted": result.telemetry.pii_redacted,
            "reranker_applied": result.telemetry.reranker_applied,
            "citation_count": len(result.citations),
        }
        return QueryResponse(
            request_id=request_id,
            answer=result.answer,
            refused=result.refused,
            refusal_reason=result.refusal_reason,
            citations=[CitationResponse(**c.model_dump()) for c in result.citations],
            telemetry=TelemetryResponse(**result.telemetry.model_dump()),
        )

    return application


app = create_app()
