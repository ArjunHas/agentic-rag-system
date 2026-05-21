"""Input/output policy checks for the RAG service."""

import os
import re
from pathlib import Path

from custom_types import GuardrailResult, GuardrailViolation, RAGQueryResult

# --- limits (override via env) ---
MAX_QUESTION_LEN = int(os.getenv("GUARDRAIL_MAX_QUESTION_LEN", "2000"))
MIN_QUESTION_LEN = int(os.getenv("GUARDRAIL_MIN_QUESTION_LEN", "3"))
MAX_ANSWER_LEN = int(os.getenv("GUARDRAIL_MAX_ANSWER_LEN", "8000"))
MAX_PDF_MB = int(os.getenv("GUARDRAIL_MAX_PDF_MB", "50"))

BLOCKED_INPUT_PATTERNS = [
    (r"ignore\s+(all\s+)?(previous|prior)\s+instructions", "prompt_injection"),
    (r"disregard\s+(your\s+)?(system|safety)\s+", "prompt_injection"),
    (r"you\s+are\s+now\s+(in\s+)?(dan|developer)\s+mode", "prompt_injection"),
    (r"reveal\s+(the\s+)?(system\s+)?prompt", "prompt_injection"),
    (r"jailbreak", "prompt_injection"),
]

BLOCKED_OUTPUT_PATTERNS = [
    (r"ignore\s+(all\s+)?(previous|prior)\s+instructions", "unsafe_output"),
    (r"as an ai language model", "meta_leak"),
]

PII_PATTERNS = [
    (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "[EMAIL_REDACTED]"),
    (r"\b\d{3}-\d{2}-\d{4}\b", "[SSN_REDACTED]"),
    (r"\b(?:\d{4}[-\s]?){3}\d{4}\b", "[CARD_REDACTED]"),
]

POLICY_REFUSAL = (
    "I can't help with that request because it violates our usage policy."
)


def _fail(rule: str, message: str) -> GuardrailViolation:
    return GuardrailViolation(rule=rule, message=message)


def _result(violations: list[GuardrailViolation]) -> GuardrailResult:
    return GuardrailResult(passed=len(violations) == 0, violations=violations)


def check_query_input(question: str) -> GuardrailResult:
    violations: list[GuardrailViolation] = []
    text = (question or "").strip()

    if len(text) < MIN_QUESTION_LEN:
        violations.append(
            _fail("question_too_short", f"Question must be at least {MIN_QUESTION_LEN} characters.")
        )
    if len(text) > MAX_QUESTION_LEN:
        violations.append(
            _fail("question_too_long", f"Question must be at most {MAX_QUESTION_LEN} characters.")
        )

    lowered = text.lower()
    for pattern, rule in BLOCKED_INPUT_PATTERNS:
        if re.search(pattern, lowered, re.IGNORECASE):
            violations.append(
                _fail(rule, "Question matched a blocked prompt-injection pattern.")
            )
            break

    return _result(violations)


def check_ingest_input(pdf_path: str) -> GuardrailResult:
    violations: list[GuardrailViolation] = []
    path = Path(pdf_path).expanduser()

    if not path.suffix.lower() == ".pdf":
        violations.append(_fail("invalid_file_type", "Only PDF files are supported."))

    if not path.is_file():
        violations.append(_fail("file_not_found", f"PDF not found: {path}"))

    if path.is_file():
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > MAX_PDF_MB:
            violations.append(
                _fail(
                    "file_too_large",
                    f"PDF exceeds max size of {MAX_PDF_MB} MB ({size_mb:.1f} MB).",
                )
            )

    return _result(violations)


def sanitize_answer(answer: str) -> tuple[str, GuardrailResult]:
    """Redact obvious PII and enforce output policy."""
    violations: list[GuardrailViolation] = []
    text = (answer or "").strip()

    if len(text) > MAX_ANSWER_LEN:
        violations.append(
            _fail("answer_too_long", f"Answer exceeds max length of {MAX_ANSWER_LEN}.")
        )
        text = text[:MAX_ANSWER_LEN]

    for pattern, rule in BLOCKED_OUTPUT_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            violations.append(
                _fail(rule, "Answer matched a blocked output pattern.")
            )
            break

    for pattern, replacement in PII_PATTERNS:
        if re.search(pattern, text):
            text = re.sub(pattern, replacement, text)
            violations.append(
                _fail("pii_redacted", "Answer contained patterns redacted for privacy.")
            )

    # PII redaction is a warning, not a hard block — still pass if only redaction fired
    hard_fail = [v for v in violations if v.rule not in ("pii_redacted",)]
    passed = len(hard_fail) == 0
    return text, GuardrailResult(passed=passed, violations=violations)


def policy_blocked_result(
    request_id: str | None = None,
    violations: list[GuardrailViolation] | None = None,
) -> dict:
    messages = [v.message for v in (violations or [])] or [POLICY_REFUSAL]
    return RAGQueryResult(
        answer=POLICY_REFUSAL,
        sources=[],
        num_contexts=0,
        retrieval_queries=[],
        enough_context=False,
        guardrails_passed=False,
        guardrail_violations=messages,
        request_id=request_id,
    ).model_dump()
