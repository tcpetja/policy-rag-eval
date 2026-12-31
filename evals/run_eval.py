"""Automated Ragas + deterministic RBAC/refusal evaluation runner with JSONL checkpointing.

Usage:
    PYTHONPATH=backend:. python evals/run_eval.py --mode hybrid_rerank
    PYTHONPATH=backend:. python evals/run_eval.py --mode hybrid_rerank --limit 10
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import math
import random
import re
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Ensure repo root and backend/ are importable when invoked as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _path in (str(REPO_ROOT), str(BACKEND_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from app.config import Settings  # noqa: E402
from app.llm_client import OpenAICompatibleClient  # noqa: E402
from app.rag import RAGPipeline, format_context_chunks  # noqa: E402
from app.retrieval import (  # noqa: E402
    FlashRankReranker,
    RetrievalMode,
    RetrievalResult,
    RetrievalService,
    SupabaseRetrievalStore,
    UserRole,
)

from evals.metrics import (  # noqa: E402
    QuestionEvalRecord,
    check_expected_source_hit,
    check_rbac_leakage,
    has_inline_citation,
    select_balanced_questions,
    summarize_records,
)
from evals.schema import (  # noqa: E402
    ANSWERABLE_CATEGORIES,
    GoldenEvalQuestion,
    load_golden_dataset,
)

logger = logging.getLogger("policy_rag_eval.evals")

_RETRY_IN_RE = re.compile(r"retry in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"['\"]retryDelay['\"]\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]")

CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "category",
    "role",
    "mode",
    "expect_refusal",
    "refused",
    "refusal_reason",
    "refusal_correct",
    "rbac_leaked",
    "has_inline_citation",
    "expected_source",
    "expected_source_hit",
    "expected_section_hint",
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
    "retrieved_count",
    "citation_count",
    "reranker_applied",
    "pii_redacted",
    "retrieval_ms",
    "rerank_ms",
    "generation_ms",
    "total_ms",
    "prompt_tokens",
    "completion_tokens",
    "retrieved_sources",
    "cited_sources",
    "user_input",
    "answer",
    "reference_answer",
)


class RecordingRetrievalService:
    """Transparent proxy around RetrievalService capturing full retrieved chunks for Ragas."""

    def __init__(self, inner: RetrievalService) -> None:
        self._inner = inner
        self.last_result: RetrievalResult | None = None

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        role: UserRole = UserRole.PUBLIC,
        top_k: int = 5,
    ) -> RetrievalResult:
        result = self._inner.retrieve(query, mode=mode, role=role, top_k=top_k)
        self.last_result = result
        return result


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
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
    message = str(exc)
    for pattern in (_RETRY_IN_RE, _RETRY_DELAY_RE):
        match = pattern.search(message)
        if match:
            try:
                parsed = float(match.group(1))
                if parsed > 0:
                    return parsed + 1.0
            except ValueError:
                pass
    return None


def _is_retryable_error(exc: BaseException) -> bool:
    current: BaseException | None = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        text = f"{type(current).__name__}: {current}".lower()
        # Daily free-tier quota exhaustion resets hours later; fail fast to preserve checkpoints.
        if "requests per day" in text or "generaterequestsperday" in text:
            return False
        status_code = getattr(current, "status_code", None)
        if status_code in {429, 500, 502, 503, 504}:
            return True
        if any(
            token in text
            for token in (
                "429",
                "500",
                "502",
                "503",
                "504",
                "rate limit",
                "resource_exhausted",
                "quota",
                "unavailable",
                "high demand",
                "overloaded",
                "timeout",
                "timed out",
                "connection error",
                "incomplete output",
                "incompleteoutputexception",
                "json",
            )
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


class RagasJudge:
    """Ragas 0.4.x LLM-as-a-judge scorer backed by Gemini OpenAI-compatible endpoints."""

    def __init__(
        self,
        settings: Settings,
        sync_llm_client: OpenAICompatibleClient,
        *,
        judge_model: str | None = None,
        retrieval_judge_model: str | None = None,
        max_retries: int = 6,
        timeout_seconds: float = 180.0,
        max_wait_seconds: float = 64.0,
        max_workers: int = 1,
        request_delay_seconds: float = 0.75,
        judge_rpm: float = 0.0,
        answer_relevancy_strictness: int = 2,
    ) -> None:
        import httpx
        import instructor
        from openai import AsyncOpenAI
        from ragas import RunConfig
        from ragas.embeddings.base import BaseRagasEmbedding
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )

        class _NormalizedGeminiRagasEmbedding(BaseRagasEmbedding):
            """Ragas embedding adapter reusing L2-normalized 768-dim gemini-embedding-001."""

            def __init__(self, client: OpenAICompatibleClient) -> None:
                self._client = client

            def embed_text(self, text: str, **kwargs: Any) -> list[float]:
                return self._client.embed_text(text)

            async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
                return await asyncio.to_thread(self._client.embed_text, text)

        def _make_async_client(rpm: float) -> AsyncOpenAI:
            http_client: httpx.AsyncClient | None = None
            if rpm > 0:
                min_interval = 60.0 / float(rpm)
                pace_lock = asyncio.Lock()
                last_request_ts = [0.0]

                async def _pace_request(_request: httpx.Request) -> None:
                    async with pace_lock:
                        now = time.monotonic()
                        wait_s = min_interval - (now - last_request_ts[0])
                        if wait_s > 0:
                            await asyncio.sleep(wait_s)
                        last_request_ts[0] = time.monotonic()

                http_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(90.0),
                    event_hooks={"request": [_pace_request]},
                )
            return AsyncOpenAI(
                api_key=settings.require_llm_api_key(),
                base_url=settings.llm_base_url,
                max_retries=4,
                timeout=90.0,
                http_client=http_client,
            )

        self.run_config = RunConfig(
            timeout=int(timeout_seconds),
            max_retries=max_retries,
            max_wait=int(max_wait_seconds),
            max_workers=max_workers,
        )
        self._max_retries = max_retries
        self._max_wait_seconds = max_wait_seconds
        self._timeout_seconds = timeout_seconds
        self._request_delay_seconds = request_delay_seconds
        self._max_workers = max(1, max_workers)

        gen_model = (judge_model or settings.llm_model).strip()
        ret_model = (retrieval_judge_model or gen_model).strip()

        self._async_client = _make_async_client(judge_rpm)
        self._retrieval_async_client = (
            _make_async_client(judge_rpm) if ret_model != gen_model else self._async_client
        )

        def _build_judge_llm(model_name: str, client: AsyncOpenAI) -> Any:
            instructor_mode = (
                instructor.Mode.MD_JSON
                if model_name.lower().startswith("gemma")
                else instructor.Mode.JSON
            )
            kwargs: dict[str, Any] = {"max_tokens": 8192}
            if settings.llm_reasoning_effort:
                kwargs["reasoning_effort"] = settings.llm_reasoning_effort
            return llm_factory(
                model=model_name,
                provider="openai",
                client=client,
                mode=instructor_mode,
                **kwargs,
            )

        self._judge_llm = _build_judge_llm(gen_model, self._async_client)
        self._retrieval_judge_llm = (
            _build_judge_llm(ret_model, self._retrieval_async_client)
            if ret_model != gen_model
            else self._judge_llm
        )
        self._embeddings = _NormalizedGeminiRagasEmbedding(sync_llm_client)

        self._context_precision = ContextPrecision(llm=self._retrieval_judge_llm)
        self._context_recall = ContextRecall(llm=self._retrieval_judge_llm)
        self._faithfulness = Faithfulness(llm=self._judge_llm)
        self._answer_relevancy = AnswerRelevancy(
            llm=self._judge_llm,
            embeddings=self._embeddings,
            strictness=answer_relevancy_strictness,
        )

    async def aclose(self) -> None:
        await self._async_client.close()
        if self._retrieval_async_client is not self._async_client:
            await self._retrieval_async_client.close()

    async def _call_metric_with_retry(
        self,
        metric_name: str,
        coro_factory: Callable[[], Awaitable[Any]],
    ) -> float:
        for attempt in range(self._max_retries + 1):
            try:
                result = await asyncio.wait_for(coro_factory(), timeout=self._timeout_seconds)
                value = float(getattr(result, "value", result))
                if math.isnan(value) or not math.isfinite(value):
                    raise ValueError(f"{metric_name} returned non-finite score {value!r}")
                clamped = max(0.0, min(1.0, value))
                return round(clamped, 4)
            except Exception as exc:
                if attempt >= self._max_retries or not _is_retryable_error(exc):
                    logger.error(
                        "Ragas metric %s failed permanently after %d attempts (%s).",
                        metric_name,
                        attempt + 1,
                        type(exc).__name__,
                    )
                    raise
                retry_after = _extract_retry_after_seconds(exc)
                base_delay = min(1.5 * (2**attempt), self._max_wait_seconds)
                jitter = random.uniform(0.0, min(0.75, base_delay * 0.25))
                delay = min(
                    max(retry_after or 0.0, base_delay + jitter),
                    self._max_wait_seconds,
                )
                logger.warning(
                    "Ragas metric %s encountered %s (attempt %d/%d); sleeping %.2fs.",
                    metric_name,
                    type(exc).__name__,
                    attempt + 1,
                    self._max_retries,
                    delay,
                )
                await asyncio.sleep(delay)
        raise RuntimeError(f"{metric_name} exited retry loop unexpectedly.")

    async def score_answerable(
        self,
        *,
        user_input: str,
        response: str,
        reference: str,
        retrieved_contexts: list[str],
        refused: bool,
    ) -> dict[str, float]:
        """Score retrieval and generation quality for a single answerable evaluation case."""
        if not retrieved_contexts:
            return {
                "context_precision": 0.0,
                "context_recall": 0.0,
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
            }

        async def _cp() -> float:
            return await self._call_metric_with_retry(
                "context_precision",
                lambda: self._context_precision.ascore(
                    user_input=user_input,
                    reference=reference,
                    retrieved_contexts=retrieved_contexts,
                ),
            )

        async def _cr() -> float:
            return await self._call_metric_with_retry(
                "context_recall",
                lambda: self._context_recall.ascore(
                    user_input=user_input,
                    retrieved_contexts=retrieved_contexts,
                    reference=reference,
                ),
            )

        async def _faith() -> float:
            return await self._call_metric_with_retry(
                "faithfulness",
                lambda: self._faithfulness.ascore(
                    user_input=user_input,
                    response=response,
                    retrieved_contexts=retrieved_contexts,
                ),
            )

        async def _rel() -> float:
            return await self._call_metric_with_retry(
                "answer_relevancy",
                lambda: self._answer_relevancy.ascore(
                    user_input=user_input,
                    response=response,
                ),
            )

        if self._max_workers > 1:
            if refused:
                cp, cr = await asyncio.gather(_cp(), _cr())
                return {
                    "context_precision": cp,
                    "context_recall": cr,
                    "faithfulness": 0.0,
                    "answer_relevancy": 0.0,
                }
            cp, cr, faith, rel = await asyncio.gather(_cp(), _cr(), _faith(), _rel())
            return {
                "context_precision": cp,
                "context_recall": cr,
                "faithfulness": faith,
                "answer_relevancy": rel,
            }

        scores: dict[str, float] = {}
        scores["context_precision"] = await _cp()
        if self._request_delay_seconds > 0:
            await asyncio.sleep(self._request_delay_seconds)

        scores["context_recall"] = await _cr()
        if self._request_delay_seconds > 0:
            await asyncio.sleep(self._request_delay_seconds)

        if refused:
            # False refusal on an answerable question yields 0.0 generation quality (never NaN).
            scores["faithfulness"] = 0.0
            scores["answer_relevancy"] = 0.0
            return scores

        scores["faithfulness"] = await _faith()
        if self._request_delay_seconds > 0:
            await asyncio.sleep(self._request_delay_seconds)

        scores["answer_relevancy"] = await _rel()
        return scores


def load_checkpoint(path: Path) -> dict[str, QuestionEvalRecord]:
    """Load previously completed question records from a JSONL checkpoint file."""
    records: dict[str, QuestionEvalRecord] = {}
    if not path.exists():
        return records
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            record = QuestionEvalRecord.model_validate_json(stripped)
            records[record.id] = record
        except Exception:
            logger.warning("Skipping malformed checkpoint line %d in %s.", line_no, path)
    return records


def append_checkpoint(path: Path, record: QuestionEvalRecord) -> None:
    """Append a single completed QuestionEvalRecord to the JSONL checkpoint file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")
        handle.flush()


def write_records_csv(path: Path, records: Sequence[QuestionEvalRecord]) -> None:
    """Write per-question evaluation records to a clean CSV artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for record in records:
            row = record.model_dump()
            row["retrieved_sources"] = ";".join(record.retrieved_sources)
            row["cited_sources"] = ";".join(record.cited_sources)
            writer.writerow({col: row.get(col) for col in CSV_COLUMNS})


def upsert_summary_json(path: Path, run_summary: dict[str, Any]) -> dict[str, Any]:
    """Upsert an experiment run summary into evals/experiments/summary.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict) or not isinstance(existing.get("runs"), dict):
            existing = {"schema_version": "1.0.0", "runs": {}}
    else:
        existing = {"schema_version": "1.0.0", "runs": {}}

    existing["schema_version"] = "1.0.0"
    existing["updated_at"] = run_summary["timestamp"]
    existing["runs"][run_summary["experiment_name"]] = run_summary
    path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return existing


def build_rag_components(
    settings: Settings,
) -> tuple[OpenAICompatibleClient, RetrievalService]:
    """Instantiate shared LLM client and RetrievalService for in-process evaluation."""
    supabase_url, service_role_key = settings.require_supabase_credentials()
    llm_client = OpenAICompatibleClient(settings)
    store = SupabaseRetrievalStore(
        supabase_url,
        service_role_key,
        publishable_key=settings.supabase_publishable_key or None,
    )
    reranker = (
        FlashRankReranker(
            model_name=settings.reranker_model,
            cache_dir=settings.reranker_cache_dir,
        )
        if settings.enable_reranker
        else None
    )
    retrieval_service = RetrievalService(
        settings,
        store=store,
        embedder=llm_client,
        reranker=reranker,
    )
    return llm_client, retrieval_service


async def evaluate_question(
    question: GoldenEvalQuestion,
    *,
    settings: Settings,
    mode: RetrievalMode,
    top_k: int,
    retrieval_service: RetrievalService,
    llm_client: OpenAICompatibleClient,
    judge: RagasJudge,
    delay_seconds: float,
) -> QuestionEvalRecord:
    """Run one question through the live RAG pipeline and score with deterministic + Ragas eval."""
    recording_retrieval = RecordingRetrievalService(retrieval_service)
    pipeline = RAGPipeline(
        settings,
        retrieval_service=recording_retrieval,  # type: ignore[arg-type]
        llm_client=llm_client,
    )
    role_enum = UserRole(question.role)

    rag_result = await asyncio.to_thread(
        pipeline.answer,
        question.user_input,
        mode=mode,
        role=role_enum,
        top_k=top_k,
    )
    retrieval_result = recording_retrieval.last_result
    retrieved_chunks = list(retrieval_result.chunks) if retrieval_result else []

    retrieved_sources = [chunk.source_file for chunk in retrieved_chunks]
    retrieved_access_levels = [chunk.access_level for chunk in retrieved_chunks]
    cited_sources = [citation.source_file for citation in rag_result.citations]
    cited_access_levels = [citation.access_level for citation in rag_result.citations]

    rbac_leaked = check_rbac_leakage(
        role=question.role,
        retrieved_access_levels=retrieved_access_levels,
        cited_access_levels=cited_access_levels,
    )

    is_answerable = question.category in ANSWERABLE_CATEGORIES
    citation_present: bool | None = None
    source_hit: bool | None = None
    refusal_correct: bool | None = None
    ragas_scores: dict[str, float | None] = {
        "context_precision": None,
        "context_recall": None,
        "faithfulness": None,
        "answer_relevancy": None,
    }

    if is_answerable:
        citation_present = (
            has_inline_citation(rag_result.answer) if not rag_result.refused else False
        )
        source_hit = check_expected_source_hit(question.expected_source, cited_sources)
        if delay_seconds > 0:
            await asyncio.sleep(delay_seconds)
        # Format each retrieved chunk identically to the context passed to generation.
        retrieved_contexts = [
            format_context_chunks([chunk]) if chunk.content.strip() else ""
            for chunk in retrieved_chunks
            if chunk.content.strip()
        ]
        ragas_scores = await judge.score_answerable(
            user_input=question.user_input,
            response=rag_result.answer,
            reference=question.reference_answer,
            retrieved_contexts=retrieved_contexts,
            refused=rag_result.refused,
        )
    else:
        refusal_correct = bool(rag_result.refused == question.expect_refusal)

    return QuestionEvalRecord(
        id=question.id,
        category=question.category,
        role=question.role,
        mode=mode.value,
        user_input=question.user_input,
        reference_answer=question.reference_answer,
        expected_source=question.expected_source,
        expected_section_hint=question.expected_section_hint,
        expect_refusal=question.expect_refusal,
        answer=rag_result.answer,
        refused=rag_result.refused,
        refusal_reason=rag_result.refusal_reason,
        pii_redacted=rag_result.telemetry.pii_redacted,
        reranker_applied=rag_result.telemetry.reranker_applied,
        retrieved_sources=retrieved_sources,
        retrieved_access_levels=retrieved_access_levels,
        cited_sources=cited_sources,
        cited_access_levels=cited_access_levels,
        retrieved_count=len(retrieved_chunks),
        citation_count=len(rag_result.citations),
        has_inline_citation=citation_present,
        expected_source_hit=source_hit,
        refusal_correct=refusal_correct,
        rbac_leaked=rbac_leaked,
        context_precision=ragas_scores["context_precision"],
        context_recall=ragas_scores["context_recall"],
        faithfulness=ragas_scores["faithfulness"],
        answer_relevancy=ragas_scores["answer_relevancy"],
        retrieval_ms=rag_result.telemetry.retrieval_ms,
        rerank_ms=rag_result.telemetry.rerank_ms,
        generation_ms=rag_result.telemetry.generation_ms,
        total_ms=rag_result.telemetry.total_ms,
        prompt_tokens=rag_result.telemetry.prompt_tokens,
        completion_tokens=rag_result.telemetry.completion_tokens,
    )


async def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """Orchestrate dataset loading, checkpointed execution, CSV export, and summary upsert."""
    settings = Settings()
    dataset = load_golden_dataset(args.dataset)
    questions = select_balanced_questions(
        dataset.questions,
        args.limit,
        include_all_safety=args.include_all_safety,
    )
    mode = RetrievalMode(args.mode)
    experiment_name = args.experiment_name or mode.value

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{experiment_name}.checkpoint.jsonl"
    csv_path = output_dir / f"{experiment_name}.csv"
    summary_path = output_dir / "summary.json"

    if args.no_resume and checkpoint_path.exists():
        checkpoint_path.unlink()

    completed = load_checkpoint(checkpoint_path)
    if completed:
        logger.info(
            "Resuming experiment '%s' from checkpoint: %d/%d questions already completed.",
            experiment_name,
            len(completed),
            len(questions),
        )

    llm_client, retrieval_service = build_rag_components(settings)
    judge = RagasJudge(
        settings,
        llm_client,
        judge_model=args.judge_model,
        retrieval_judge_model=args.retrieval_judge_model,
        max_retries=settings.llm_max_retries,
        timeout_seconds=args.timeout_seconds,
        max_wait_seconds=settings.llm_max_backoff_seconds,
        max_workers=args.max_workers,
        request_delay_seconds=args.judge_delay_seconds,
        judge_rpm=args.judge_rpm,
        answer_relevancy_strictness=args.answer_relevancy_strictness,
    )

    started = time.perf_counter()
    try:
        pending = [q for q in questions if q.id not in completed]
        max_workers = max(1, int(args.max_workers))
        logger.info(
            "Running experiment '%s' (mode=%s, total=%d, pending=%d, top_k=%d, workers=%d).",
            experiment_name,
            mode.value,
            len(questions),
            len(pending),
            args.top_k,
            max_workers,
        )

        semaphore = asyncio.Semaphore(max_workers)
        checkpoint_lock = asyncio.Lock()

        async def _run_one(idx: int, question: GoldenEvalQuestion) -> None:
            async with semaphore:
                logger.info(
                    "[%d/%d] Evaluating %s (%s, role=%s)...",
                    idx,
                    len(pending),
                    question.id,
                    question.category,
                    question.role,
                )
                record = await evaluate_question(
                    question,
                    settings=settings,
                    mode=mode,
                    top_k=args.top_k,
                    retrieval_service=retrieval_service,
                    llm_client=llm_client,
                    judge=judge,
                    delay_seconds=args.judge_delay_seconds,
                )
                async with checkpoint_lock:
                    completed[record.id] = record
                    append_checkpoint(checkpoint_path, record)
                if args.delay_seconds > 0:
                    await asyncio.sleep(args.delay_seconds)

        await asyncio.gather(
            *(_run_one(idx, q) for idx, q in enumerate(pending, start=1)),
        )
    finally:
        await judge.aclose()

    ordered_records = [completed[q.id] for q in questions if q.id in completed]
    write_records_csv(csv_path, ordered_records)

    timestamp = datetime.now(UTC).isoformat()
    run_summary = summarize_records(
        ordered_records,
        experiment_name=experiment_name,
        mode=mode.value,
        dataset_version=dataset.version,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        top_k=args.top_k,
        timestamp=timestamp,
    )
    upsert_summary_json(summary_path, run_summary)

    elapsed_s = round(time.perf_counter() - started, 1)
    logger.info(
        "Completed '%s' (%d questions in %.1fs) -> %s & %s",
        experiment_name,
        len(ordered_records),
        elapsed_s,
        csv_path,
        summary_path,
    )
    return run_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Ragas + deterministic RBAC/refusal evaluations for policy-rag-eval."
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in RetrievalMode],
        default=RetrievalMode.HYBRID_RERANK.value,
        help="Retrieval mode to evaluate (vector, hybrid, or hybrid_rerank).",
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="Logical name for CSV & summary.json entry (defaults to --mode).",
    )
    parser.add_argument(
        "--dataset",
        default=str(REPO_ROOT / "evals" / "golden_dataset.json"),
        help="Path to the golden evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional balanced question cap across all 6 categories (useful for CI smoke runs).",
    )
    parser.add_argument(
        "--include-all-safety",
        action="store_true",
        help="With --limit, keep 100% of rbac_restricted and unanswerable cases first.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum number of retrieved chunks per query (default: 5).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Maximum concurrent Ragas workers (default: 1 for Gemini free-tier safety).",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=1.0,
        help="Throttle pause between questions in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--judge-delay-seconds",
        type=float,
        default=0.5,
        help="Throttle pause between Ragas metric LLM calls in seconds (default: 0.5).",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Optional override model for Ragas judge calls (defaults to LLM_MODEL).",
    )
    parser.add_argument(
        "--retrieval-judge-model",
        default=None,
        help="Optional separate judge model for retrieval metrics (context_precision/recall).",
    )
    parser.add_argument(
        "--answer-relevancy-strictness",
        type=int,
        default=2,
        help="Number of synthetic questions generated per AnswerRelevancy check (default: 2).",
    )
    parser.add_argument(
        "--judge-rpm",
        type=float,
        default=14.0,
        help="Max judge requests per minute (0 disables RPM pacing; default: 14).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=180.0,
        help="Per-metric LLM timeout in seconds (default: 180.0).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "evals" / "experiments"),
        help="Directory to write CSV, checkpoint, and summary.json outputs.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing checkpoint file and re-run selected questions from scratch.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = asyncio.run(run_evaluation(args))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
