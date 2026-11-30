"""Turn a computed result into prose, and verify it before returning it.

The model's only job here is language. Numbers are pre-rounded to two decimals
in code before the prompt is built, so the model copies figures rather than
producing them, and the exact values travel alongside for a UI that wants to
show full precision.

Every answer is checked: each number in the prose must be accounted for by the
computed table, the coverage counts, or the question itself. A failure is not
logged and shipped - the prose is discarded and a templated summary takes its
place, because showing a fabricated number with a warning still shows it.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

from app.compute.types import ComputeResult
from app.config import Settings, get_settings
from app.llm.client import load_prompt, structured_call
from app.llm.faithfulness import (
    Figure,
    allowed_numbers,
    format_number,
    unsupported_numbers,
)
from app.llm.types import TokenUsage

logger = logging.getLogger(__name__)

PROMPT_VERSION = "answerer_v1"

# The PRD's cap on rows shown to the model.
MAX_ROWS_TO_MODEL = 50

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer"],
    "properties": {"answer": {"type": "string"}},
}


@dataclass(frozen=True)
class Answer:
    """Prose plus everything needed to trust and annotate it."""

    text: str
    figures: list[Figure] = field(default_factory=list)
    source_title: str = ""
    source_url: str = ""
    # A full sentence, not ComputeResult's short phrase: this is the only
    # place a capped download is reported, and a UI shows it verbatim.
    coverage: str = ""
    used_fallback: bool = False
    violations: list[float] = field(default_factory=list)
    model: str = ""
    prompt_version: str = PROMPT_VERSION
    usage: TokenUsage = field(default_factory=TokenUsage)

    @property
    def is_verified(self) -> bool:
        """True when the model's own prose survived the faithfulness check."""
        return not self.used_fallback


def source_url(resource_id: str) -> str:
    return f"https://data.gov.in/resource/{resource_id}"


def render_table(result: ComputeResult) -> tuple[str, list[Figure]]:
    """Format the result for the prompt, and collect the exact values.

    Numbers are rounded here, in code, so the model has nothing to round. Each
    rounded figure keeps a reference to the float it came from, which is what
    a UI needs to show full precision on hover.
    """
    lines: list[str] = []
    figures: list[Figure] = []
    for row in result.table[:MAX_ROWS_TO_MODEL]:
        parts: list[str] = []
        for key, value in row.items():
            if isinstance(value, bool) or value is None:
                parts.append(f"{key}: n/a")
                continue
            if isinstance(value, int | float):
                shown = format_number(value)
                parts.append(f"{key}: {shown}")
                figures.append(Figure(display=shown, exact=float(value), label=key))
            else:
                parts.append(f"{key}: {value}")
        lines.append("  " + ", ".join(parts))

    omitted = max(0, len(result.table) - MAX_ROWS_TO_MODEL)
    if omitted:
        lines.append(f"  ... {omitted} more rows not shown")
    return "\n".join(lines) or "  (no rows)", figures


def coverage_line(
    result: ComputeResult, rows_available: int | None = None, truncated: bool = False
) -> str:
    """State what the figures rest on, including rows never downloaded.

    `result.coverage` describes the rows the COMPUTATION saw. When the fetch
    was capped, rows exist that it never saw, and reporting "all 2,000 rows"
    would be true of the computation and misleading about the data.
    """
    if truncated and rows_available:
        coverage = (
            f"Computed from {result.rows_used:,} rows, but the dataset holds "
            f"{rows_available:,} matching rows and the download was capped - "
            "these figures cover only part of the data."
        )
    else:
        coverage = f"Computed from {result.coverage}."
    if result.rows_excluded:
        coverage += f" {result.rows_excluded:,} rows could not be used"
        if result.excluded_values:
            coverage += f" (values seen: {', '.join(result.excluded_values)})"
        coverage += "."
    return coverage


def build_input(
    question: str,
    result: ComputeResult,
    title: str,
    rows_available: int | None = None,
    truncated: bool = False,
) -> str:
    table, _ = render_table(result)
    coverage = coverage_line(result, rows_available, truncated)
    return (
        f"QUESTION\n{question}\n\n"
        f"RESULT\n{table}\n\n"
        f"COVERAGE\n{coverage}\n\n"
        f"SOURCE\n{title}"
    )


def templated_answer(question: str, result: ComputeResult, title: str) -> str:
    """The fallback. Deterministic, dull, and correct by construction.

    Used when the model's prose contains a number the result cannot account
    for. It states the same figures without any language risk.
    """
    if not result.table:
        return (
            f"No matching data was found for this question in {title}. "
            f"Computed from {result.coverage}."
        )

    head = result.table[0]
    if len(result.table) == 1 and not result.group_by:
        value = next(
            (format_number(v) for v in head.values() if isinstance(v, int | float)),
            "not available",
        )
        measure = result.column or "rows"
        body = f"The {result.op} of {measure} is {value}."
    else:
        body = (
            f"The {result.op} was computed across {len(result.table):,} "
            f"{', '.join(result.group_by) or 'group'} values; the full table is shown below."
        )

    caveat = ""
    if result.rows_excluded:
        caveat = (
            f" This covers {result.coverage}: {result.rows_excluded:,} rows held "
            f"values that are not numbers"
            + (f" ({', '.join(result.excluded_values)})" if result.excluded_values else "")
            + "."
        )
    return f"{body}{caveat} Source: {title}."


async def write_answer(
    question: str,
    result: ComputeResult,
    resource_id: str,
    dataset_title: str,
    rows_available: int | None = None,
    truncated: bool = False,
    settings: Settings | None = None,
) -> Answer:
    """Write and verify an answer. Never returns unverified prose."""
    settings = settings or get_settings()
    _, figures = render_table(result)
    url = source_url(resource_id)

    allowed = allowed_numbers(
        table=result.table[:MAX_ROWS_TO_MODEL],
        extra_sources=[question, dataset_title],
        counts=[result.rows_input, result.rows_used, result.rows_excluded],
    )

    def fallback(violations: list[float]) -> Answer:
        return Answer(
            text=templated_answer(question, result, dataset_title),
            figures=figures,
            source_title=dataset_title,
            source_url=url,
            coverage=coverage_line(result, rows_available, truncated),
            used_fallback=True,
            violations=violations,
            prompt_version=PROMPT_VERSION,
        )

    response = await structured_call(
        instructions=load_prompt(PROMPT_VERSION),
        user_input=build_input(question, result, dataset_title, rows_available, truncated),
        schema=ANSWER_SCHEMA,
        schema_name="answer",
        reasoning_effort=settings.answerer_reasoning_effort,
        settings=settings,
    )

    text = str(response.data.get("answer") or "").strip()
    if not text:
        logger.warning("answerer returned no text; using the templated summary")
        return fallback([])

    violations = unsupported_numbers(text, allowed)
    if violations:
        logger.warning(
            "faithfulness check FAILED: %s not found in the computed result; "
            "discarding the model's prose",
            violations,
        )
        answer = fallback(violations)
        return Answer(
            text=answer.text,
            figures=figures,
            source_title=dataset_title,
            source_url=url,
            coverage=coverage_line(result, rows_available, truncated),
            used_fallback=True,
            violations=violations,
            model=response.model,
            prompt_version=PROMPT_VERSION,
            usage=response.usage,
        )

    return Answer(
        text=text,
        figures=figures,
        source_title=dataset_title,
        source_url=url,
        coverage=result.coverage,
        used_fallback=False,
        model=response.model,
        prompt_version=PROMPT_VERSION,
        usage=response.usage,
    )
