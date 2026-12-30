"""Unit tests for Pydantic settings, L2 normalization, batching, and 429 retries."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from app.config import Settings
from app.llm_client import OpenAICompatibleClient, l2_normalize
from openai import RateLimitError
from pydantic import SecretStr


def _make_rate_limit_error(retry_after: str | None = None) -> RateLimitError:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    request = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/")
    response = httpx.Response(status_code=429, headers=headers, request=request)
    return RateLimitError("Rate limit exceeded", response=response, body={"error": "rate_limit"})


def _make_embedding_response(vectors: list[tuple[int, list[float]]]) -> SimpleNamespace:
    return SimpleNamespace(data=[SimpleNamespace(index=idx, embedding=vec) for idx, vec in vectors])


class _FakeEmbeddingsAPI:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(kwargs)


class _FakeOpenAIClient:
    def __init__(self, embedding_handler: Any) -> None:
        self.embeddings = _FakeEmbeddingsAPI(embedding_handler)


def test_l2_normalize_produces_unit_vector() -> None:
    raw = [3.0, 4.0, 0.0]
    normalized = l2_normalize(raw)
    assert math.isclose(normalized[0], 0.6, rel_tol=1e-9)
    assert math.isclose(normalized[1], 0.8, rel_tol=1e-9)
    assert math.isclose(normalized[2], 0.0, abs_tol=1e-9)
    norm = math.sqrt(sum(v * v for v in normalized))
    assert math.isclose(norm, 1.0, rel_tol=1e-9)


def test_l2_normalize_rejects_empty_and_zero_vectors() -> None:
    with pytest.raises(ValueError, match="empty"):
        l2_normalize([])
    with pytest.raises(ValueError, match="zero-norm"):
        l2_normalize([0.0, 0.0, 0.0])


def test_settings_defaults_to_gemini_openai_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "EMBEDDING_MODEL",
        "EMBEDDING_DIMENSIONS",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.embedding_dimensions == 768

    with pytest.raises(ValueError, match="LLM_API_KEY"):
        settings.require_llm_api_key()


def test_embed_texts_batches_orders_and_normalizes() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key=SecretStr("test-key"),
        embedding_dimensions=4,
        embedding_batch_size=2,
        ingest_request_delay_seconds=0.0,
    )

    def handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        batch: list[str] = kwargs["input"]
        # Return reversed index order to ensure client sorts by item.index
        items = [(idx, [float(idx + 1), 2.0, 2.0, 0.0]) for idx in reversed(range(len(batch)))]
        return _make_embedding_response(items)

    fake_openai = _FakeOpenAIClient(handler)
    sleeps: list[float] = []
    client = OpenAICompatibleClient(
        settings,
        client=fake_openai,  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
        jitter_fn=lambda _a, _b: 0.0,
    )

    vectors = client.embed_texts(["a", "b", "c", "d", "e"])
    assert len(vectors) == 5
    assert len(fake_openai.embeddings.calls) == 3
    assert [len(call["input"]) for call in fake_openai.embeddings.calls] == [2, 2, 1]
    assert all(call["dimensions"] == 4 for call in fake_openai.embeddings.calls)
    assert all(call["model"] == "gemini-embedding-001" for call in fake_openai.embeddings.calls)

    for vec in vectors:
        assert len(vec) == 4
        assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-9)

    # First element of each batch had index=0 -> [1, 2, 2, 0] -> normalized [1/3, 2/3, 2/3, 0]
    assert math.isclose(vectors[0][0], 1.0 / 3.0, rel_tol=1e-9)


def test_embed_texts_retries_on_http_429_with_exponential_backoff() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key=SecretStr("test-key"),
        embedding_dimensions=3,
        llm_max_retries=3,
        llm_initial_backoff_seconds=1.0,
        llm_max_backoff_seconds=10.0,
        ingest_request_delay_seconds=0.0,
    )

    attempts = {"count": 0}

    def flaky_handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise _make_rate_limit_error()
        if attempts["count"] == 2:
            raise _make_rate_limit_error(retry_after="3.5")
        return _make_embedding_response([(0, [0.0, 3.0, 4.0])])

    fake_openai = _FakeOpenAIClient(flaky_handler)
    sleeps: list[float] = []
    client = OpenAICompatibleClient(
        settings,
        client=fake_openai,  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
        jitter_fn=lambda _a, _b: 0.0,
    )

    result = client.embed_text("POPIA Section 72")
    assert attempts["count"] == 3
    assert sleeps == [1.0, 3.5]
    assert math.isclose(result[1], 0.6, rel_tol=1e-9)
    assert math.isclose(result[2], 0.8, rel_tol=1e-9)


def test_embed_texts_raises_when_429_retries_exhausted() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key=SecretStr("test-key"),
        embedding_dimensions=3,
        llm_max_retries=2,
        llm_initial_backoff_seconds=0.5,
        llm_max_backoff_seconds=5.0,
    )

    fake_openai = _FakeOpenAIClient(lambda _kwargs: (_ for _ in ()).throw(_make_rate_limit_error()))
    sleeps: list[float] = []
    client = OpenAICompatibleClient(
        settings,
        client=fake_openai,  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
        jitter_fn=lambda _a, _b: 0.0,
    )

    with pytest.raises(RateLimitError):
        client.embed_text("always rate limited")

    assert sleeps == [0.5, 1.0]


def test_embed_texts_handles_none_index_from_gemini_batch_response() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key=SecretStr("test-key"),
        embedding_dimensions=3,
        embedding_batch_size=2,
        ingest_request_delay_seconds=0.0,
    )

    def gemini_style_handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=None, embedding=[3.0, 4.0, 0.0]),
                SimpleNamespace(index=None, embedding=[0.0, 0.0, 5.0]),
            ]
        )

    fake_openai = _FakeOpenAIClient(gemini_style_handler)
    client = OpenAICompatibleClient(
        settings,
        client=fake_openai,  # type: ignore[arg-type]
        sleep_fn=lambda _s: None,
        jitter_fn=lambda _a, _b: 0.0,
    )

    vectors = client.embed_texts(["first", "second"])
    assert len(vectors) == 2
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-9)
    assert math.isclose(vectors[1][2], 1.0, rel_tol=1e-9)


def test_embed_texts_parses_gemini_retry_in_body_hint() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key=SecretStr("test-key"),
        embedding_dimensions=3,
        llm_max_retries=2,
        llm_initial_backoff_seconds=1.0,
        llm_max_backoff_seconds=64.0,
    )

    attempts = {"count": 0}

    def handler(_kwargs: dict[str, Any]) -> SimpleNamespace:
        attempts["count"] += 1
        if attempts["count"] == 1:
            req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/")
            resp = httpx.Response(status_code=429, request=req)
            raise RateLimitError(
                "Quota exceeded. Please retry in 24.5s.",
                response=resp,
                body={"error": "RESOURCE_EXHAUSTED"},
            )
        return _make_embedding_response([(0, [0.0, 3.0, 4.0])])

    fake_openai = _FakeOpenAIClient(handler)
    sleeps: list[float] = []
    client = OpenAICompatibleClient(
        settings,
        client=fake_openai,  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
        jitter_fn=lambda _a, _b: 0.0,
    )

    vec = client.embed_text("retry hint test")
    assert len(sleeps) == 1
    assert math.isclose(sleeps[0], 25.5, rel_tol=1e-9)
    assert math.isclose(vec[2], 0.8, rel_tol=1e-9)
