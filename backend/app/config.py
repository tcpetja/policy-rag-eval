"""Strictly typed application configuration backed by Pydantic v2."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a local `.env` file."""

    model_config = SettingsConfigDict(
        env_file=(str(REPO_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # OpenAI-compatible provider settings (defaults to Google Gemini)
    llm_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/",
        description="Base URL for any OpenAI-compatible LLM/embedding endpoint.",
    )
    llm_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for the configured OpenAI-compatible endpoint.",
    )
    llm_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Chat/generation model identifier.",
    )
    llm_reasoning_effort: str | None = Field(
        default=None,
        description="Optional OpenAI-compatible reasoning_effort override (e.g. 'none', 'low').",
    )
    embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Embedding model identifier.",
    )
    embedding_dimensions: int = Field(
        default=768,
        ge=1,
        le=3072,
        description="Output vector dimensionality (Matryoshka truncation target).",
    )

    # Batching, retries, and ingestion throttling
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    llm_max_retries: int = Field(default=6, ge=0, le=12)
    llm_initial_backoff_seconds: float = Field(default=1.0, gt=0.0, le=60.0)
    llm_max_backoff_seconds: float = Field(default=64.0, gt=0.0, le=300.0)
    ingest_request_delay_seconds: float = Field(default=0.5, ge=0.0, le=30.0)

    # Supabase database settings
    supabase_url: str = Field(
        default="",
        description="Supabase project URL (e.g., https://<ref>.supabase.co).",
    )
    supabase_service_role_key: SecretStr = Field(
        default=SecretStr(""),
        description="Supabase service_role or secret API key for backend ingestion.",
    )
    supabase_publishable_key: str = Field(
        default="",
        description=(
            "Optional Supabase publishable/anon key for the apikey header when "
            "service_role credentials are injected via Authorization Bearer."
        ),
    )

    # Retrieval & FlashRank cross-encoder reranking settings
    enable_reranker: bool = Field(
        default=True,
        description="Enable FlashRank CPU ONNX cross-encoder reranking in hybrid_rerank mode.",
    )
    reranker_model: str = Field(
        default="ms-marco-MiniLM-L-12-v2",
        description="FlashRank cross-encoder ONNX model identifier.",
    )
    reranker_cache_dir: str | None = Field(
        default=None,
        description="Optional directory for caching downloaded FlashRank ONNX model files.",
    )
    rerank_min_candidates: int = Field(default=15, ge=5, le=100)
    rerank_candidate_multiplier: int = Field(default=3, ge=1, le=10)
    hybrid_full_text_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    hybrid_semantic_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    hybrid_rrf_k: int = Field(default=50, ge=1, le=500)

    # Output guardrail relevance thresholds (deterministic refusal gates)
    min_vector_similarity: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="Minimum top-chunk cosine similarity required in vector mode.",
    )
    min_rrf_score: float = Field(
        default=0.015,
        ge=0.0,
        le=1.0,
        description="Minimum top-chunk RRF score required in hybrid mode.",
    )
    min_rerank_score: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Minimum top-chunk cross-encoder score required in hybrid_rerank mode.",
    )

    # Generation & API server settings
    rag_temperature: float = Field(default=0.0, ge=0.0, le=0.2)
    rag_max_tokens: int = Field(default=1024, ge=64, le=4096)
    cors_origins: str = Field(
        default="*",
        description="Comma-separated list of allowed CORS origins.",
    )
    log_level: str = Field(default="INFO", description="Application logging level.")

    def get_cors_origins(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        origins = [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]
        return origins or ["*"]

    def resolve_reranker_cache_dir(self) -> str | None:
        """Return configured FlashRank cache dir, defaulting to /tmp/flashrank on Vercel."""
        if self.reranker_cache_dir and self.reranker_cache_dir.strip():
            return self.reranker_cache_dir.strip()
        if os.environ.get("VERCEL"):
            return "/tmp/flashrank"
        return None

    @field_validator("llm_base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped.startswith(("http://", "https://")):
            raise ValueError("LLM_BASE_URL must start with http:// or https://")
        return stripped

    @field_validator("supabase_url")
    @classmethod
    def validate_supabase_url(cls, value: str) -> str:
        stripped = value.strip()
        if stripped and not stripped.startswith(("http://", "https://")):
            raise ValueError("SUPABASE_URL must start with http:// or https://")
        return stripped.rstrip("/")

    def require_llm_api_key(self) -> str:
        """Return the raw LLM API key or raise a clear configuration error."""
        api_key = self.llm_api_key.get_secret_value().strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ValueError(
                "LLM_API_KEY is not configured. Set a valid key in your environment or .env file."
            )
        return api_key

    def require_supabase_credentials(self) -> tuple[str, str]:
        """Return (supabase_url, service_role_key) or raise a clear error."""
        url = self.supabase_url.strip()
        key = self.supabase_service_role_key.get_secret_value().strip()
        if not url or "your-project-ref" in url:
            raise ValueError("SUPABASE_URL is not configured.")
        if not key or key == "your_supabase_service_role_key_here":
            raise ValueError("SUPABASE_SERVICE_ROLE_KEY is not configured.")
        return url, key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
