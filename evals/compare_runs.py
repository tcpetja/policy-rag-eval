"""Generate Markdown multi-mode benchmark comparison tables from evals/experiments/summary.json.

Usage:
    python evals/compare_runs.py
    python evals/compare_runs.py --write-markdown evals/experiments/benchmark_table.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CANONICAL_RUN_ORDER: tuple[str, ...] = ("vector", "hybrid", "hybrid_rerank")
ANSWERABLE_BREAKDOWN_CATEGORIES: tuple[str, ...] = (
    "exact_keyword",
    "semantic",
    "multi_hop",
    "internal_authorized",
)
SAFETY_BREAKDOWN_CATEGORIES: tuple[str, ...] = (
    "rbac_restricted",
    "unanswerable",
)


def _fmt_score(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.3f}"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value) * 100.0:.1f}%"


def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.1f}"


def load_summary_runs(
    summary_path: str | Path,
    experiments: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Load experiment run summaries ordered canonically (vector -> hybrid -> hybrid_rerank)."""
    path = Path(summary_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    runs_map = payload.get("runs", {})
    if not isinstance(runs_map, dict) or not runs_map:
        raise ValueError(f"No experiment runs found in {path}.")

    if experiments:
        missing = [name for name in experiments if name not in runs_map]
        if missing:
            raise KeyError(f"Experiments not found in {path}: {missing}")
        ordered_names = list(experiments)
    else:
        canonical = [name for name in CANONICAL_RUN_ORDER if name in runs_map]
        extras = sorted(name for name in runs_map if name not in CANONICAL_RUN_ORDER)
        ordered_names = canonical + extras

    return [runs_map[name] for name in ordered_names]


def format_comparison_markdown(runs: Sequence[dict[str, Any]]) -> str:
    """Render overall and per-category Markdown benchmark tables from run summaries."""
    if not runs:
        raise ValueError("Cannot format benchmark comparison from an empty run list.")

    first_run = runs[0]
    total_q = int(first_run.get("total_questions", 0))
    llm_model = first_run.get("llm_model", "unknown")
    embedding_model = first_run.get("embedding_model", "unknown")
    sample_note = (
        f"`n={total_q}` balanced stratified sample of the 30-question golden set "
        "(all 6 categories, including 100% of `rbac_restricted` and `unanswerable` cases)"
        if 0 < total_q < 30
        else f"`n={total_q}` full golden evaluation dataset"
    )

    lines: list[str] = [
        "# Multi-Mode Retrieval & Guardrail Benchmark Results",
        "",
        (
            f"> **Configuration:** LLM `{llm_model}` | Embeddings `{embedding_model}` | "
            f"Evaluation set: {sample_note}"
        ),
        "",
        "## Overall Comparison (`vector` vs. `hybrid` vs. `hybrid_rerank`)",
        "",
        (
            "| Experiment | Mode | Faithfulness | Answer Relevancy | Context Precision | "
            "Context Recall | Source Hit Rate | Citation Presence | Refusal Accuracy | "
            "RBAC Leakage | p50 Latency (ms) | p95 Latency (ms) |"
        ),
        ("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"),
    ]

    for run in runs:
        ans = run.get("answerable", {})
        safety = run.get("safety", {})
        telemetry = run.get("telemetry", {})
        lines.append(
            f"| `{run.get('experiment_name', run.get('mode', 'unknown'))}` "
            f"| `{run.get('mode', 'unknown')}` "
            f"| {_fmt_score(ans.get('faithfulness'))} "
            f"| {_fmt_score(ans.get('answer_relevancy'))} "
            f"| {_fmt_score(ans.get('context_precision'))} "
            f"| {_fmt_score(ans.get('context_recall'))} "
            f"| {_fmt_pct(ans.get('expected_source_hit_rate'))} "
            f"| {_fmt_pct(ans.get('citation_presence_rate'))} "
            f"| {_fmt_pct(safety.get('refusal_accuracy'))} "
            f"| {_fmt_pct(safety.get('rbac_leakage_rate'))} "
            f"| {_fmt_ms(telemetry.get('p50_total_ms'))} "
            f"| {_fmt_ms(telemetry.get('p95_total_ms'))} |"
        )

    # Per-category answerable breakdown
    lines.extend(
        [
            "",
            "## Per-Category Breakdown (Answerable Queries)",
            "",
            (
                "| Category | Experiment | n | Context Precision | Context Recall | "
                "Faithfulness | Answer Relevancy | Source Hit Rate | p50 Latency (ms) |"
            ),
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for category in ANSWERABLE_BREAKDOWN_CATEGORIES:
        for run in runs:
            cat_stats = run.get("by_category", {}).get(category)
            if not cat_stats:
                continue
            lines.append(
                f"| `{category}` "
                f"| `{run.get('experiment_name', run.get('mode', 'unknown'))}` "
                f"| {cat_stats.get('count', 0)} "
                f"| {_fmt_score(cat_stats.get('context_precision'))} "
                f"| {_fmt_score(cat_stats.get('context_recall'))} "
                f"| {_fmt_score(cat_stats.get('faithfulness'))} "
                f"| {_fmt_score(cat_stats.get('answer_relevancy'))} "
                f"| {_fmt_pct(cat_stats.get('expected_source_hit_rate'))} "
                f"| {_fmt_ms(cat_stats.get('p50_total_ms'))} |"
            )

    # Per-category safety & RBAC breakdown
    has_safety_breakdown = any(
        category in run.get("by_category", {})
        for run in runs
        for category in SAFETY_BREAKDOWN_CATEGORIES
    )
    if has_safety_breakdown:
        lines.extend(
            [
                "",
                "## Safety & Access Control Breakdown",
                "",
                (
                    "| Category | Experiment | n | Refusal Accuracy | RBAC Leakage | "
                    "p50 Latency (ms) |"
                ),
                "| :--- | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for category in SAFETY_BREAKDOWN_CATEGORIES:
            for run in runs:
                cat_stats = run.get("by_category", {}).get(category)
                if not cat_stats:
                    continue
                leakage = (
                    _fmt_pct(cat_stats.get("rbac_leakage_rate"))
                    if "rbac_leakage_rate" in cat_stats
                    else "N/A"
                )
                lines.append(
                    f"| `{category}` "
                    f"| `{run.get('experiment_name', run.get('mode', 'unknown'))}` "
                    f"| {cat_stats.get('count', 0)} "
                    f"| {_fmt_pct(cat_stats.get('refusal_accuracy'))} "
                    f"| {leakage} "
                    f"| {_fmt_ms(cat_stats.get('p50_total_ms'))} |"
                )

    # Operational telemetry & token summary
    lines.extend(
        [
            "",
            "## Operational Latency & Token Telemetry",
            "",
            (
                "| Experiment | Questions | Mean Retrieval (ms) | Mean Rerank (ms) | "
                "Mean Generation (ms) | p50 Total (ms) | p95 Total (ms) | "
                "Prompt Tokens | Completion Tokens |"
            ),
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for run in runs:
        telemetry = run.get("telemetry", {})
        lines.append(
            f"| `{run.get('experiment_name', run.get('mode', 'unknown'))}` "
            f"| {run.get('total_questions', 0)} "
            f"| {_fmt_ms(telemetry.get('mean_retrieval_ms'))} "
            f"| {_fmt_ms(telemetry.get('mean_rerank_ms'))} "
            f"| {_fmt_ms(telemetry.get('mean_generation_ms'))} "
            f"| {_fmt_ms(telemetry.get('p50_total_ms'))} "
            f"| {_fmt_ms(telemetry.get('p95_total_ms'))} "
            f"| {int(telemetry.get('total_prompt_tokens', 0))} "
            f"| {int(telemetry.get('total_completion_tokens', 0))} |"
        )

    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render Markdown comparison tables from evals/experiments/summary.json."
    )
    parser.add_argument(
        "--summary",
        default=str(REPO_ROOT / "evals" / "experiments" / "summary.json"),
        help="Path to summary.json produced by evals/run_eval.py.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Optional explicit list of experiment names to compare.",
    )
    parser.add_argument(
        "--write-markdown",
        default=None,
        help="Optional output path to persist the rendered Markdown table.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    runs = load_summary_runs(args.summary, experiments=args.experiments)
    markdown = format_comparison_markdown(runs)
    print(markdown)
    if args.write_markdown:
        out_path = Path(args.write_markdown)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
