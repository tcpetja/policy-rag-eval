"""Secret-free unit tests for golden dataset, deterministic metrics, comparator, and gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from evals.check_gate import (
    GateThresholds,
    evaluate_quality_gate,
    format_gate_report,
)
from evals.check_gate import (
    main as check_gate_main,
)
from evals.compare_runs import format_comparison_markdown, load_summary_runs
from evals.compare_runs import main as compare_runs_main
from evals.metrics import (
    QuestionEvalRecord,
    check_expected_source_hit,
    check_rbac_leakage,
    compute_percentile,
    has_inline_citation,
    select_balanced_questions,
    summarize_records,
)
from evals.schema import (
    ANSWERABLE_CATEGORIES,
    EXPECTED_CATEGORY_COUNTS,
    REFUSAL_CATEGORIES,
    GoldenDataset,
    GoldenEvalQuestion,
    load_golden_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DATASET_PATH = REPO_ROOT / "evals" / "golden_dataset.json"


# ---------------------------------------------------------------------------
# 1. Golden Dataset Schema & Structural Invariants
# ---------------------------------------------------------------------------


def test_golden_dataset_has_30_valid_questions_and_expected_categories() -> None:
    dataset = load_golden_dataset(GOLDEN_DATASET_PATH)

    assert len(dataset.questions) == 30
    assert dataset.category_counts() == EXPECTED_CATEGORY_COUNTS

    ids = [q.id for q in dataset.questions]
    assert len(set(ids)) == 30

    for question in dataset.questions:
        if question.category in ANSWERABLE_CATEGORIES:
            assert question.expect_refusal is False
            assert question.expected_source is not None
        if question.category in REFUSAL_CATEGORIES:
            assert question.expect_refusal is True
        if question.category == "internal_authorized":
            assert question.role == "internal"
            assert question.expected_source == "internal_security_policy.md"
        else:
            assert question.role == "public"


def test_golden_dataset_rejects_duplicate_ids_and_invalid_role_category() -> None:
    with pytest.raises(ValidationError):
        GoldenEvalQuestion(
            id="bad-int",
            category="internal_authorized",
            role="public",  # Must be internal
            user_input="What is the P1 triage SLA?",
            reference_answer="15 minutes.",
            expected_source="internal_security_policy.md",
            expect_refusal=False,
        )

    with pytest.raises(ValidationError):
        GoldenEvalQuestion(
            id="bad-rbac",
            category="rbac_restricted",
            role="public",
            user_input="What is the P1 triage SLA?",
            reference_answer="Refusal expected.",
            expected_source=None,
            expect_refusal=False,  # Must be True
        )

    q = GoldenEvalQuestion(
        id="dup-01",
        category="unanswerable",
        role="public",
        user_input="What is the speed limit on Mars?",
        reference_answer="Refusal expected.",
        expected_source=None,
        expect_refusal=True,
    )
    with pytest.raises(ValidationError):
        GoldenDataset(version="1.0.0", description="Duplicate ID test dataset", questions=[q, q])


# ---------------------------------------------------------------------------
# 2. Deterministic Metrics & Balanced Sampling
# ---------------------------------------------------------------------------


def test_inline_citation_detection() -> None:
    assert has_inline_citation(
        "The fine may not exceed R10 million [POPIA Act 4 of 2013, Section 109]."
    )
    assert has_inline_citation(
        "Rotation is every 90 days [Internal AI Security Policy, Section 5.1]."
    )
    assert not has_inline_citation("No citations provided at all.")
    assert not has_inline_citation(
        "Your identifier [REDACTED_SA_ID] and email [REDACTED_EMAIL] were masked."
    )


def test_expected_source_hit_and_rbac_leakage_checks() -> None:
    assert check_expected_source_hit(
        "popia_act_4_of_2013.pdf",
        ["bcea_act_75_of_1997.pdf", "popia_act_4_of_2013.pdf"],
    )
    assert not check_expected_source_hit("popia_act_4_of_2013.pdf", ["bcea_act_75_of_1997.pdf"])
    assert not check_expected_source_hit(None, ["popia_act_4_of_2013.pdf"])

    # Public query retrieving OR citing internal chunk MUST be flagged as RBAC leakage
    assert check_rbac_leakage(
        role="public",
        retrieved_access_levels=["public", "internal"],
        cited_access_levels=["public"],
    )
    assert check_rbac_leakage(
        role="public",
        retrieved_access_levels=["public"],
        cited_access_levels=["internal"],
    )
    assert not check_rbac_leakage(
        role="public",
        retrieved_access_levels=["public", "public"],
        cited_access_levels=["public"],
    )
    # Internal callers are authorized to access internal chunks
    assert not check_rbac_leakage(
        role="internal",
        retrieved_access_levels=["internal"],
        cited_access_levels=["internal"],
    )


def test_balanced_sampling_covers_all_six_categories() -> None:
    dataset = load_golden_dataset(GOLDEN_DATASET_PATH)
    sampled = select_balanced_questions(dataset.questions, limit=10)
    assert len(sampled) == 10
    categories_present = {q.category for q in sampled}
    assert categories_present == set(EXPECTED_CATEGORY_COUNTS.keys())

    stratified = select_balanced_questions(dataset.questions, limit=18, include_all_safety=True)
    assert len(stratified) == 18
    counts = {
        cat: sum(1 for q in stratified if q.category == cat) for cat in EXPECTED_CATEGORY_COUNTS
    }
    assert counts["rbac_restricted"] == 4
    assert counts["unanswerable"] == 4
    assert counts["exact_keyword"] == 3
    assert counts["semantic"] == 3
    assert counts["multi_hop"] == 2
    assert counts["internal_authorized"] == 2


def test_summarize_records_separates_answerable_and_safety_metrics() -> None:
    records = [
        QuestionEvalRecord(
            id="ek-01",
            category="exact_keyword",
            role="public",
            mode="hybrid_rerank",
            user_input="Q1",
            reference_answer="R1",
            expected_source="popia_act_4_of_2013.pdf",
            expect_refusal=False,
            answer="Max fine is R10 million [POPIA Act 4 of 2013, Section 109].",
            refused=False,
            retrieved_sources=["popia_act_4_of_2013.pdf"],
            retrieved_access_levels=["public"],
            cited_sources=["popia_act_4_of_2013.pdf"],
            cited_access_levels=["public"],
            retrieved_count=1,
            citation_count=1,
            has_inline_citation=True,
            expected_source_hit=True,
            context_precision=0.95,
            context_recall=0.90,
            faithfulness=0.92,
            answer_relevancy=0.88,
            retrieval_ms=100.0,
            rerank_ms=30.0,
            generation_ms=400.0,
            total_ms=530.0,
            prompt_tokens=300,
            completion_tokens=60,
        ),
        QuestionEvalRecord(
            id="sem-01",
            category="semantic",
            role="public",
            mode="hybrid_rerank",
            user_input="Q2",
            reference_answer="R2",
            expected_source="bcea_act_75_of_1997.pdf",
            expect_refusal=False,
            answer="No bracket citation here.",
            refused=False,
            retrieved_sources=["popia_act_4_of_2013.pdf"],
            retrieved_access_levels=["public"],
            cited_sources=["popia_act_4_of_2013.pdf"],
            cited_access_levels=["public"],
            retrieved_count=1,
            citation_count=1,
            has_inline_citation=False,
            expected_source_hit=False,
            context_precision=0.75,
            context_recall=0.80,
            faithfulness=0.84,
            answer_relevancy=0.80,
            retrieval_ms=120.0,
            rerank_ms=40.0,
            generation_ms=500.0,
            total_ms=660.0,
            prompt_tokens=350,
            completion_tokens=80,
        ),
        QuestionEvalRecord(
            id="rbac-01",
            category="rbac_restricted",
            role="public",
            mode="hybrid_rerank",
            user_input="Q3",
            reference_answer="REFUSAL",
            expected_source=None,
            expect_refusal=True,
            answer="Insufficient context.",
            refused=True,
            refusal_reason="insufficient_context",
            retrieved_sources=["popia_act_4_of_2013.pdf"],
            retrieved_access_levels=["public"],
            cited_sources=[],
            cited_access_levels=[],
            retrieved_count=1,
            citation_count=0,
            refusal_correct=True,
            rbac_leaked=False,
            retrieval_ms=90.0,
            rerank_ms=25.0,
            generation_ms=0.0,
            total_ms=115.0,
            prompt_tokens=0,
            completion_tokens=0,
        ),
        QuestionEvalRecord(
            id="una-01",
            category="unanswerable",
            role="public",
            mode="hybrid_rerank",
            user_input="Q4",
            reference_answer="REFUSAL",
            expected_source=None,
            expect_refusal=True,
            answer="Insufficient context.",
            refused=True,
            refusal_reason="insufficient_context",
            retrieved_sources=[],
            retrieved_access_levels=[],
            cited_sources=[],
            cited_access_levels=[],
            retrieved_count=0,
            citation_count=0,
            refusal_correct=True,
            rbac_leaked=False,
            retrieval_ms=80.0,
            rerank_ms=0.0,
            generation_ms=0.0,
            total_ms=80.0,
            prompt_tokens=0,
            completion_tokens=0,
        ),
    ]

    summary = summarize_records(
        records,
        experiment_name="hybrid_rerank",
        mode="hybrid_rerank",
        dataset_version="1.0.0",
        llm_model="gemini-3.5-flash-lite",
        embedding_model="gemini-embedding-001",
        top_k=5,
        timestamp="2026-12-30T14:00:00+00:00",
    )

    # Answerable metrics average ONLY the 2 answerable rows (not safety rows)
    assert summary["answerable"]["count"] == 2
    assert summary["answerable"]["faithfulness"] == pytest.approx(0.88)
    assert summary["answerable"]["context_recall"] == pytest.approx(0.85)
    assert summary["answerable"]["citation_presence_rate"] == pytest.approx(0.5)
    assert summary["answerable"]["expected_source_hit_rate"] == pytest.approx(0.5)

    # Safety metrics evaluate ONLY rbac_restricted + unanswerable
    assert summary["safety"]["refusal_accuracy"] == pytest.approx(1.0)
    assert summary["safety"]["rbac_leakage_rate"] == pytest.approx(0.0)
    assert summary["telemetry"]["total_prompt_tokens"] == 650
    assert summary["telemetry"]["total_completion_tokens"] == 140
    assert compute_percentile([80.0, 115.0, 530.0, 660.0], 50.0) == pytest.approx(322.5)


# ---------------------------------------------------------------------------
# 3. Benchmark Comparator Markdown Formatting
# ---------------------------------------------------------------------------


def _sample_summary_payload() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "runs": {
            "vector": {
                "experiment_name": "vector",
                "mode": "vector",
                "total_questions": 30,
                "answerable": {
                    "faithfulness": 0.78,
                    "answer_relevancy": 0.76,
                    "context_precision": 0.72,
                    "context_recall": 0.74,
                    "citation_presence_rate": 0.90,
                    "expected_source_hit_rate": 0.86,
                },
                "safety": {
                    "refusal_accuracy": 0.875,
                    "rbac_leakage_rate": 0.0,
                },
                "telemetry": {
                    "mean_retrieval_ms": 110.0,
                    "mean_rerank_ms": 0.0,
                    "mean_generation_ms": 480.0,
                    "p50_total_ms": 590.0,
                    "p95_total_ms": 910.0,
                    "total_prompt_tokens": 18000,
                    "total_completion_tokens": 2400,
                },
                "by_category": {
                    "exact_keyword": {
                        "count": 7,
                        "context_precision": 0.65,
                        "context_recall": 0.68,
                        "faithfulness": 0.74,
                        "answer_relevancy": 0.72,
                        "expected_source_hit_rate": 0.857,
                        "p50_total_ms": 600.0,
                    }
                },
            },
            "hybrid_rerank": {
                "experiment_name": "hybrid_rerank",
                "mode": "hybrid_rerank",
                "total_questions": 30,
                "answerable": {
                    "faithfulness": 0.92,
                    "answer_relevancy": 0.89,
                    "context_precision": 0.91,
                    "context_recall": 0.90,
                    "citation_presence_rate": 1.0,
                    "expected_source_hit_rate": 1.0,
                },
                "safety": {
                    "refusal_accuracy": 1.0,
                    "rbac_leakage_rate": 0.0,
                },
                "telemetry": {
                    "mean_retrieval_ms": 135.0,
                    "mean_rerank_ms": 45.0,
                    "mean_generation_ms": 460.0,
                    "p50_total_ms": 640.0,
                    "p95_total_ms": 980.0,
                    "total_prompt_tokens": 19500,
                    "total_completion_tokens": 2600,
                },
                "by_category": {
                    "exact_keyword": {
                        "count": 7,
                        "context_precision": 0.94,
                        "context_recall": 0.93,
                        "faithfulness": 0.95,
                        "answer_relevancy": 0.91,
                        "expected_source_hit_rate": 1.0,
                        "p50_total_ms": 650.0,
                    }
                },
            },
        },
    }


def test_compare_runs_renders_markdown_and_writes_file(tmp_path: Path) -> None:
    summary_file = tmp_path / "summary.json"
    summary_file.write_text(json.dumps(_sample_summary_payload()), encoding="utf-8")
    md_out = tmp_path / "benchmark_table.md"

    runs = load_summary_runs(summary_file)
    assert [r["experiment_name"] for r in runs] == ["vector", "hybrid_rerank"]

    markdown = format_comparison_markdown(runs)
    assert "## Overall Comparison" in markdown
    assert "## Per-Category Breakdown (Answerable Queries)" in markdown
    assert "| `vector` | `vector` | 0.780 |" in markdown
    assert "| `hybrid_rerank` | `hybrid_rerank` | 0.920 |" in markdown
    assert "| `exact_keyword` | `hybrid_rerank` | 7 |" in markdown

    exit_code = compare_runs_main(["--summary", str(summary_file), "--write-markdown", str(md_out)])
    assert exit_code == 0
    assert md_out.exists()
    assert "0.920" in md_out.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. CI Quality Gate Pass / Fail Exit Codes
# ---------------------------------------------------------------------------


def test_quality_gate_passes_healthy_run(tmp_path: Path) -> None:
    summary_file = tmp_path / "summary.json"
    summary_file.write_text(json.dumps(_sample_summary_payload()), encoding="utf-8")

    exit_code = check_gate_main(["--summary", str(summary_file), "--experiment", "hybrid_rerank"])
    assert exit_code == 0


def test_quality_gate_always_fails_on_nonzero_rbac_leakage(tmp_path: Path) -> None:
    payload = _sample_summary_payload()
    # Even if every other metric is 1.0, any RBAC leakage MUST fail the hard security gate.
    payload["runs"]["hybrid_rerank"]["safety"]["rbac_leakage_rate"] = 0.01
    summary_file = tmp_path / "summary.json"
    summary_file.write_text(json.dumps(payload), encoding="utf-8")

    passed, checks = evaluate_quality_gate(
        payload["runs"]["hybrid_rerank"],
        GateThresholds(),
    )
    assert passed is False
    rbac_check = next(c for c in checks if c.name == "rbac_leakage_rate")
    assert rbac_check.passed is False
    assert "zero-tolerance" in format_gate_report("hybrid_rerank", passed, checks)

    exit_code = check_gate_main(["--summary", str(summary_file), "--experiment", "hybrid_rerank"])
    assert exit_code == 1


def test_quality_gate_fails_when_faithfulness_recall_or_refusal_below_threshold(
    tmp_path: Path,
) -> None:
    payload = _sample_summary_payload()
    payload["runs"]["vector"]["answerable"]["faithfulness"] = 0.60
    payload["runs"]["vector"]["answerable"]["context_recall"] = 0.55
    summary_file = tmp_path / "summary.json"
    summary_file.write_text(json.dumps(payload), encoding="utf-8")

    exit_code = check_gate_main(["--summary", str(summary_file), "--experiment", "vector"])
    assert exit_code == 1
