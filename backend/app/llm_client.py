"""OpenAI-compatible LLM and embedding client with L2 normalization and 429 retries."""

from __future__ import annotations

import logging
import math
import random
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

from app.config import Settings

logger = logging.getLogger(__name__)

_GEMINI_RETRY_IN_RE = re.compile(r"retry in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)
_GEMINI_RETRY_DELAY_RE = re.compile(r"['\"]retryDelay['\"]\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]")


@dataclass(frozen=True)
class ChatCompletionResult:
    """Structured chat completion payload with token accounting."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """L2-normalize a dense embedding vector to unit length.

    Truncated Matryoshka embeddings (e.g., gemini-embedding-001 at 768 dims) are not
    guaranteed to be unit-norm by default. Normalizing before storage preserves exact
    cosine similarity equivalence across dot-product and cosine-distance indexes.
    """
    if not vector:
        raise ValueError("Cannot L2-normalize an empty vector.")

    norm = math.sqrt(sum(float(x) * float(x) for x in vector))
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError("Cannot L2-normalize a zero-norm or non-finite vector.")

    return [float(x) / norm for x in vector]


def _extract_retry_after(error: RateLimitError) -> float | None:
    """Parse HTTP Retry-After header or Gemini RPC retryDelay hint if present."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        raw_value = headers.get("retry-after") or headers.get("Retry-After")
        if raw_value is not None:
            try:
                parsed = float(raw_value)
                if parsed > 0:
                    return parsed
            except (TypeError, ValueError):
                pass

    message = str(error)
    for pattern in (_GEMINI_RETRY_IN_RE, _GEMINI_RETRY_DELAY_RE):
        match = pattern.search(message)
        if match:
            try:
                parsed = float(match.group(1))
                if parsed > 0:
                    return parsed + 1.0
            except ValueError:
                pass
    return None


class OpenAICompatibleClient:
    """Provider-agnostic OpenAI SDK wrapper (Gemini, AI Gateway, Ollama, etc.)."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: OpenAI | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self._settings = settings
        self._sleep = sleep_fn
        self._jitter = jitter_fn
        self._client = client or OpenAI(
            api_key=settings.require_llm_api_key(),
            base_url=settings.llm_base_url,
            max_retries=0,  # We control 429 exponential-backoff retries explicitly.
        )

    @property
    def embedding_model(self) -> str:
        return self._settings.embedding_model

    @property
    def embedding_dimensions(self) -> int:
        return self._settings.embedding_dimensions

    @property
    def llm_model(self) -> str:
        return self._settings.llm_model

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        base_delay = min(
            self._settings.llm_initial_backoff_seconds * (2**attempt),
            self._settings.llm_max_backoff_seconds,
        )
        jitter = self._jitter(0.0, min(0.5, base_delay * 0.25))
        computed = min(base_delay + jitter, self._settings.llm_max_backoff_seconds)
        if retry_after is not None:
            return min(max(retry_after, computed), self._settings.llm_max_backoff_seconds)
        return computed

    def _execute_with_retry(self, operation_name: str, fn: Callable[[], Any]) -> Any:
        """Execute an OpenAI SDK call with exponential backoff on HTTP 429 / transient errors."""
        max_retries = self._settings.llm_max_retries
        for attempt in range(max_retries + 1):
            try:
                return fn()
            except RateLimitError as exc:
                if attempt >= max_retries:
                    logger.error(
                        "%s exhausted retries (%d) after HTTP 429 rate limit.",
                        operation_name,
                        max_retries,
                    )
                    raise
                delay = self._compute_backoff(attempt, retry_after=_extract_retry_after(exc))
                logger.warning(
                    "%s hit HTTP 429 (attempt %d/%d); sleeping %.2fs before retry.",
                    operation_name,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                self._sleep(delay)
            except APIConnectionError:
                if attempt >= max_retries:
                    raise
                delay = self._compute_backoff(attempt)
                logger.warning(
                    "%s encountered connection error (attempt %d/%d); sleeping %.2fs.",
                    operation_name,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                self._sleep(delay)
            except APIStatusError as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code not in {429, 500, 502, 503, 504} or attempt >= max_retries:
                    raise
                delay = self._compute_backoff(attempt)
                logger.warning(
                    "%s returned HTTP %s (attempt %d/%d); sleeping %.2fs.",
                    operation_name,
                    status_code,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                self._sleep(delay)

        raise RuntimeError(f"{operation_name} exited retry loop unexpectedly.")

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        request_delay_seconds: float | None = None,
    ) -> list[list[float]]:
        """Embed a sequence of texts in batches and return L2-normalized vectors."""
        if not texts:
            return []

        effective_batch_size = batch_size or self._settings.embedding_batch_size
        if effective_batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        delay = (
            self._settings.ingest_request_delay_seconds
            if request_delay_seconds is None
            else request_delay_seconds
        )

        normalized_embeddings: list[list[float]] = []
        total_batches = math.ceil(len(texts) / effective_batch_size)

        for batch_idx in range(total_batches):
            start = batch_idx * effective_batch_size
            batch = list(texts[start : start + effective_batch_size])

            response = self._execute_with_retry(
                f"embeddings.create(batch={batch_idx + 1}/{total_batches})",
                lambda b=batch: self._client.embeddings.create(
                    model=self.embedding_model,
                    input=b,
                    dimensions=self.embedding_dimensions,
                ),
            )

            ordered = (
                sorted(response.data, key=lambda item: item.index)
                if all(item.index is not None for item in response.data)
                else list(response.data)
            )
            if len(ordered) != len(batch):
                raise RuntimeError(
                    f"Embedding provider returned {len(ordered)} vectors for batch of {len(batch)}."
                )

            for item in ordered:
                vec = item.embedding
                if len(vec) != self.embedding_dimensions:
                    raise ValueError(
                        f"Expected embedding dimension {self.embedding_dimensions}, got {len(vec)}."
                    )
                normalized_embeddings.append(l2_normalize(vec))

            if delay > 0 and batch_idx + 1 < total_batches:
                self._sleep(delay)

        return normalized_embeddings

    def embed_text(self, text: str) -> list[float]:
        """Embed a single text string and return its L2-normalized vector."""
        return self.embed_texts([text], batch_size=1, request_delay_seconds=0.0)[0]

    def chat_completion_with_usage(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ChatCompletionResult:
        """Generate a chat completion and return text along with token usage telemetry."""
        payload: dict[str, Any] = {
            "model": self.llm_model,
            "messages": list(messages),
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if self._settings.llm_reasoning_effort:
            payload["reasoning_effort"] = self._settings.llm_reasoning_effort

        response = self._execute_with_retry(
            "chat.completions.create",
            lambda: self._client.chat.completions.create(**payload),
        )
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return ChatCompletionResult(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=str(getattr(response, "model", None) or self.llm_model),
        )

    def chat_completion(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a chat completion via the OpenAI-compatible endpoint."""
        return self.chat_completion_with_usage(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        ).content
