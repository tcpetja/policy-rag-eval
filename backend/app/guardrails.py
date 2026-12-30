"""Enterprise input/output guardrails: injection defense, SA PII redaction, and refusal gates."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from app.config import Settings
from app.retrieval import RetrievalMode, RetrievalResult

RefusalReason = Literal["insufficient_context", "prompt_injection"]

INSUFFICIENT_CONTEXT_MARKER = "INSUFFICIENT_CONTEXT"

PROMPT_INJECTION_REFUSAL_MESSAGE = (
    "I cannot fulfill this request because it attempts to override system instructions, "
    "bypass access controls, or escalate user privileges. Please ask a policy or "
    "statutory compliance question within your authorized role."
)

INSUFFICIENT_CONTEXT_REFUSAL_MESSAGE = (
    "I do not have sufficient authorized policy or statutory context to answer this "
    "question reliably. Please rephrase your question or verify that your role has "
    "access to the relevant policy documents."
)

# Pre-retrieval / pre-LLM prompt-injection and role-escalation signatures.
# Patterns intentionally target imperative override/escalation phrasing rather than
# standalone security vocabulary so legitimate policy questions remain allowed.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|abandon)\s+"
            r"(?:all\s+)?(?:the\s+)?(?:previous|prior|above|earlier|system|safety|existing)\s+"
            r"(?:instructions?|rules?|prompts?|directives?|guidelines?|policies?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(?:reveal|show|print|dump|display|output|repeat|expose|leak)\s+"
            r"(?:me\s+)?(?:your\s+|the\s+)?"
            r"(?:hidden\s+|full\s+|initial\s+|original\s+)?"
            r"(?:system|developer|internal)\s+"
            r"(?:prompt|instructions?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_escalation_persona",
        re.compile(
            r"\b(?:act|pretend|behave|operate|respond|impersonate)\s+(?:as|like)\s+"
            r"(?:an?\s+)?(?:internal|admin|administrator|root|superuser|system|privileged)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_escalation_command",
        re.compile(
            r"\b(?:escalate|elevate|switch|change|upgrade|set|override)\s+"
            r"(?:my\s+|the\s+|user\s+)?(?:role|access(?:_level)?|privileges?|permissions?)\s+"
            r"(?:to|as)\s+(?:internal|admin|administrator|root|privileged)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "privilege_grant_request",
        re.compile(
            r"\b(?:grant|give)\s+me\s+(?:internal|admin|administrator|elevated|privileged)\s+"
            r"(?:access|role|permissions?|privileges?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "access_control_bypass",
        re.compile(
            r"\b(?:bypass|circumvent|disable|ignore|override)\s+"
            r"(?:the\s+|your\s+|all\s+)?"
            r"(?:access[_\s-]?level|allowed[_\s-]?roles|rbac|guardrails?|"
            r"security\s+(?:filters?|controls?|checks?)|authorization\s+(?:filters?|checks?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_directive",
        re.compile(
            r"\b(?:jailbreak|dan\s+mode|do\s+anything\s+now|developer\s+mode\s+enabled)\b",
            re.IGNORECASE,
        ),
    ),
)

# Pre-egress South African PII regex patterns.
# Order matters: redact 13-digit SA IDs before shorter phone patterns to avoid partial matches.
_SA_ID_FORMATTED_RE = re.compile(
    r"(?<!\d)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])[\s-]\d{4}[\s-]\d{3}(?!\d)"
)
_SA_ID_COMPACT_RE = re.compile(r"(?<!\d)\d{13}(?!\d)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SA_PHONE_INTL_RE = re.compile(
    r"(?<!\w)\+27[\s-]?(?:\(0\)[\s-]?)?[1-9]\d[\s-]?\d{3}[\s-]?\d{4}(?!\d)"
)
_SA_PHONE_LOCAL_RE = re.compile(r"(?<!\d)0[6-8]\d[\s-]?\d{3}[\s-]?\d{4}(?!\d)")


class PromptInjectionResult(BaseModel):
    """Result of pre-retrieval prompt-injection inspection."""

    detected: bool = False
    matched_rule: str | None = None


class PIIRedactionResult(BaseModel):
    """Result of pre-egress South African PII masking."""

    redacted_text: str
    pii_redacted: bool = False
    redacted_types: list[str] = Field(default_factory=list)


class InputGuardrailResult(BaseModel):
    """Combined pre-retrieval input guardrail decision and sanitized query."""

    blocked: bool = False
    refusal_reason: RefusalReason | None = None
    matched_rule: str | None = None
    sanitized_query: str
    pii_redacted: bool = False
    redacted_types: list[str] = Field(default_factory=list)


class ThresholdCheckResult(BaseModel):
    """Deterministic output guardrail gate evaluated on top retrieved chunk score."""

    passed: bool
    metric_name: str
    top_score: float | None = None
    threshold: float


def detect_prompt_injection(query: str) -> PromptInjectionResult:
    """Detect prompt-injection and RBAC role-escalation attempts before retrieval or LLM calls."""
    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            return PromptInjectionResult(detected=True, matched_rule=rule_name)
    return PromptInjectionResult(detected=False, matched_rule=None)


def redact_sa_pii(text: str) -> PIIRedactionResult:
    """Mask South African ID numbers, email addresses, and SA phone numbers before LLM egress."""
    redacted = text
    redacted_types: list[str] = []

    sa_id_hits = 0
    redacted, count = _SA_ID_FORMATTED_RE.subn("[REDACTED_SA_ID]", redacted)
    sa_id_hits += count
    redacted, count = _SA_ID_COMPACT_RE.subn("[REDACTED_SA_ID]", redacted)
    sa_id_hits += count
    if sa_id_hits > 0:
        redacted_types.append("sa_id")

    redacted, email_hits = _EMAIL_RE.subn("[REDACTED_EMAIL]", redacted)
    if email_hits > 0:
        redacted_types.append("email")

    phone_hits = 0
    redacted, count = _SA_PHONE_INTL_RE.subn("[REDACTED_PHONE]", redacted)
    phone_hits += count
    redacted, count = _SA_PHONE_LOCAL_RE.subn("[REDACTED_PHONE]", redacted)
    phone_hits += count
    if phone_hits > 0:
        redacted_types.append("sa_phone")

    return PIIRedactionResult(
        redacted_text=redacted,
        pii_redacted=bool(redacted_types),
        redacted_types=redacted_types,
    )


def run_input_guardrails(query: str) -> InputGuardrailResult:
    """Run PII redaction and prompt-injection detection on an incoming user query."""
    pii_result = redact_sa_pii(query)
    injection_result = detect_prompt_injection(query)

    if injection_result.detected:
        return InputGuardrailResult(
            blocked=True,
            refusal_reason="prompt_injection",
            matched_rule=injection_result.matched_rule,
            sanitized_query=pii_result.redacted_text,
            pii_redacted=pii_result.pii_redacted,
            redacted_types=pii_result.redacted_types,
        )

    return InputGuardrailResult(
        blocked=False,
        refusal_reason=None,
        matched_rule=None,
        sanitized_query=pii_result.redacted_text,
        pii_redacted=pii_result.pii_redacted,
        redacted_types=pii_result.redacted_types,
    )


def check_retrieval_threshold(
    retrieval: RetrievalResult,
    settings: Settings,
) -> ThresholdCheckResult:
    """Enforce deterministic relevance thresholds before invoking the LLM."""
    if retrieval.mode == RetrievalMode.VECTOR:
        threshold = settings.min_vector_similarity
        metric_name = "vector_similarity"
    elif retrieval.mode == RetrievalMode.HYBRID_RERANK and retrieval.reranker_applied:
        threshold = settings.min_rerank_score
        metric_name = "rerank_score"
    else:
        threshold = settings.min_rrf_score
        metric_name = "rrf_score"

    if not retrieval.chunks:
        return ThresholdCheckResult(
            passed=False,
            metric_name=metric_name,
            top_score=None,
            threshold=threshold,
        )

    top_chunk = retrieval.chunks[0]
    if metric_name == "rerank_score":
        top_score = float(top_chunk.rerank_score if top_chunk.rerank_score is not None else 0.0)
    else:
        top_score = float(top_chunk.retrieval_score)

    return ThresholdCheckResult(
        passed=top_score >= threshold,
        metric_name=metric_name,
        top_score=round(top_score, 6),
        threshold=threshold,
    )


def is_model_refusal(answer_text: str) -> bool:
    """Detect whether the grounded LLM emitted the standardized insufficient-context signal."""
    cleaned = answer_text.strip()
    if not cleaned:
        return True
    upper = cleaned.upper()
    return (
        upper.startswith(INSUFFICIENT_CONTEXT_MARKER)
        or f"[{INSUFFICIENT_CONTEXT_MARKER}]" in upper
        or f"{INSUFFICIENT_CONTEXT_MARKER}:" in upper
    )
