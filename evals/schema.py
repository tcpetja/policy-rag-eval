"""Pydantic v2 schema and validator for the golden evaluation dataset."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

EvalCategory = Literal[
    "exact_keyword",
    "semantic",
    "multi_hop",
    "internal_authorized",
    "rbac_restricted",
    "unanswerable",
]
EvalRole = Literal["public", "internal"]

ANSWERABLE_CATEGORIES: frozenset[EvalCategory] = frozenset(
    {"exact_keyword", "semantic", "multi_hop", "internal_authorized"}
)
REFUSAL_CATEGORIES: frozenset[EvalCategory] = frozenset({"rbac_restricted", "unanswerable"})
EXPECTED_CATEGORY_COUNTS: dict[EvalCategory, int] = {
    "exact_keyword": 7,
    "semantic": 7,
    "multi_hop": 4,
    "internal_authorized": 4,
    "rbac_restricted": 4,
    "unanswerable": 4,
}


class GoldenEvalQuestion(BaseModel):
    """Single grounded evaluation case for policy-rag-eval."""

    id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9_-]+$")
    category: EvalCategory
    role: EvalRole
    user_input: str = Field(min_length=5, max_length=2000)
    reference_answer: str = Field(min_length=5, max_length=4000)
    expected_source: str | None = Field(default=None, max_length=256)
    expected_section_hint: str | None = Field(default=None, max_length=256)
    expect_refusal: bool

    @model_validator(mode="after")
    def validate_category_invariants(self) -> GoldenEvalQuestion:
        """Enforce enterprise category, RBAC role, and refusal consistency rules."""
        if self.category in ANSWERABLE_CATEGORIES:
            if self.expect_refusal:
                raise ValueError(
                    f"Question '{self.id}' in category '{self.category}' must have "
                    "expect_refusal=False."
                )
            if not self.expected_source:
                raise ValueError(f"Answerable question '{self.id}' must specify expected_source.")
        if self.category in REFUSAL_CATEGORIES and not self.expect_refusal:
            raise ValueError(
                f"Question '{self.id}' in category '{self.category}' must have expect_refusal=True."
            )
        if self.category == "internal_authorized" and self.role != "internal":
            raise ValueError(
                f"Question '{self.id}' in category 'internal_authorized' must use role='internal'."
            )
        if self.category != "internal_authorized" and self.role != "public":
            raise ValueError(
                f"Question '{self.id}' in category '{self.category}' must use role='public'."
            )
        return self


class GoldenDataset(BaseModel):
    """Container for the full golden evaluation dataset with structural invariants."""

    version: str = Field(min_length=1, max_length=32)
    description: str = Field(min_length=10, max_length=1000)
    questions: list[GoldenEvalQuestion] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_ids(self) -> GoldenDataset:
        """Ensure every evaluation question has a unique identifier."""
        ids = [q.id for q in self.questions]
        duplicates = sorted({qid for qid in ids if ids.count(qid) > 1})
        if duplicates:
            raise ValueError(f"Duplicate question IDs found: {duplicates}")
        return self

    def category_counts(self) -> dict[str, int]:
        """Return question counts grouped by evaluation category."""
        return dict(Counter(q.category for q in self.questions))


def load_golden_dataset(path: str | Path) -> GoldenDataset:
    """Load and validate a golden evaluation dataset JSON file."""
    dataset_path = Path(path)
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return GoldenDataset.model_validate(raw)
