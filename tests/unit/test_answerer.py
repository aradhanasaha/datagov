"""Tests for the answerer. Fully mocked - these spend nothing."""

from typing import Any

import pytest

from app.compute.types import ComputeResult
from app.llm import answerer as answerer_module
from app.llm.answerer import (
    MAX_ROWS_TO_MODEL,
    PROMPT_VERSION,
    build_input,
    coverage_line,
    render_table,
    source_url,
    templated_answer,
    write_answer,
)
from app.llm.client import LlmResponse, load_prompt
from app.llm.types import TokenUsage

TITLE = "State/UT-wise Smart Metering Works"
RID = "res-123"

PARTIAL = ComputeResult(
    op="mean",
    column="meters",
    group_by=[],
    table=[{"mean": 3274520.782608696}],
    rows_input=29,
    rows_used=23,
    rows_excluded=6,
    excluded_values=["NA"],
    notes=["6 of 29 rows excluded: value not numeric (values seen: NA)"],
)

GROUPED = ComputeResult(
    op="sum",
    column="meters",
    group_by=["state"],
    table=[
        {"state": "Kerala", "sum": 900.0, "rows_used": 8, "rows_excluded": 0},
        {"state": "Punjab", "sum": 4182.5, "rows_used": 3, "rows_excluded": 1},
    ],
    rows_input=12,
    rows_used=11,
    rows_excluded=1,
)

EMPTY = ComputeResult(op="mean", column="meters", group_by=[], rows_input=0)


def _patch_llm(monkeypatch: pytest.MonkeyPatch, answer_text: str) -> dict[str, Any]:
    """Replace the API call with a canned response."""
    captured: dict[str, Any] = {}

    async def fake_call(**kwargs: Any) -> LlmResponse:
        captured.update(kwargs)
        return LlmResponse(
            data={"answer": answer_text}, usage=TokenUsage(400, 60, 0), model="gpt-5-nano"
        )

    monkeypatch.setattr(answerer_module, "structured_call", fake_call)
    return captured


# --- the prompt ------------------------------------------------------------


def test_prompt_forbids_calculating() -> None:
    prompt = load_prompt(PROMPT_VERSION)
    assert "do not calculate" in prompt.casefold()


def test_prompt_requires_stating_partial_coverage() -> None:
    assert "coverage" in load_prompt(PROMPT_VERSION).casefold()


def test_numbers_are_pre_rounded_before_the_model_sees_them() -> None:
    """The model copies a figure; it never rounds one."""
    rendered, _ = render_table(PARTIAL)
    assert "3,274,520.78" in rendered
    assert "3274520.782608696" not in rendered


def test_exact_values_are_kept_for_the_ui() -> None:
    _, figures = render_table(PARTIAL)
    assert figures[0].display == "3,274,520.78"
    assert figures[0].exact == pytest.approx(3274520.782608696)
    assert figures[0].label == "mean"


def test_the_coverage_line_states_the_exclusion() -> None:
    text = build_input("How many meters?", PARTIAL, TITLE)
    assert "23 of 29 rows" in text
    assert "NA" in text


def test_large_tables_are_truncated_for_the_prompt() -> None:
    big = ComputeResult(
        op="sum",
        column="v",
        group_by=["k"],
        table=[{"k": f"g{i}", "sum": float(i)} for i in range(MAX_ROWS_TO_MODEL + 20)],
        rows_input=70,
        rows_used=70,
    )
    rendered, _ = render_table(big)
    assert "20 more rows not shown" in rendered


def test_source_url_is_built_from_the_resource_id() -> None:
    assert source_url(RID).endswith(RID)


# --- the templated fallback ------------------------------------------------


def test_templated_answer_states_the_figure_and_the_coverage() -> None:
    text = templated_answer("q", PARTIAL, TITLE)
    assert "3,274,520.78" in text
    assert "23 of 29 rows" in text
    assert TITLE in text


def test_templated_answer_handles_no_rows() -> None:
    text = templated_answer("q", EMPTY, TITLE)
    assert "No matching data" in text


def test_templated_answer_describes_a_grouped_result() -> None:
    text = templated_answer("q", GROUPED, TITLE)
    assert "state" in text


# --- the verified path -----------------------------------------------------


async def test_faithful_prose_is_returned_as_written(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_llm(
        monkeypatch,
        "Across the 23 of 29 states that reported, the mean was 3,274,520.78 meters.",
    )
    answer = await write_answer("How many meters?", PARTIAL, RID, TITLE)
    assert answer.is_verified
    assert not answer.used_fallback
    assert "3,274,520.78" in answer.text
    assert answer.violations == []


async def test_provenance_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_llm(monkeypatch, "The mean was 3,274,520.78 across 23 of 29 rows.")
    answer = await write_answer("q", PARTIAL, RID, TITLE)
    assert answer.model == "gpt-5-nano"
    assert answer.prompt_version == PROMPT_VERSION
    assert answer.usage.input_tokens == 400
    assert answer.source_url.endswith(RID)


async def test_figures_accompany_a_verified_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tooltip data must be there whether or not the check passed."""
    _patch_llm(monkeypatch, "The mean was 3,274,520.78 across 23 of 29 rows.")
    answer = await write_answer("q", PARTIAL, RID, TITLE)
    assert answer.figures and answer.figures[0].exact == pytest.approx(3274520.782608696)


# --- the check actually rejects --------------------------------------------


async def test_an_invented_number_discards_the_prose(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a warning: an answer that shows a fabricated number with a caveat
    still shows the fabricated number."""
    _patch_llm(monkeypatch, "The mean was 9,999,999.00 meters.")
    answer = await write_answer("q", PARTIAL, RID, TITLE)
    assert answer.used_fallback
    assert not answer.is_verified
    assert 9999999.0 in answer.violations
    assert "9,999,999" not in answer.text
    assert "3,274,520.78" in answer.text


async def test_an_approximation_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_llm(monkeypatch, "The mean was about 3.3 million meters.")
    answer = await write_answer("q", PARTIAL, RID, TITLE)
    assert answer.used_fallback


async def test_a_self_computed_total_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_llm(monkeypatch, "Kerala 900 and Punjab 4,182.5, totalling 5,082.5.")
    answer = await write_answer("q", GROUPED, RID, TITLE)
    assert answer.used_fallback
    assert 5082.5 in answer.violations


async def test_empty_model_output_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_llm(monkeypatch, "   ")
    answer = await write_answer("q", PARTIAL, RID, TITLE)
    assert answer.used_fallback
    assert answer.violations == []


async def test_the_fallback_still_carries_source_and_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_llm(monkeypatch, "The mean was 9,999,999.00 meters.")
    answer = await write_answer("q", PARTIAL, RID, TITLE)
    assert answer.source_title == TITLE
    assert "23 of 29 rows" in answer.coverage
    assert answer.figures


# --- a capped download is not "all the rows" -------------------------------


def test_coverage_reports_rows_the_fetch_never_saw() -> None:
    """ComputeResult.coverage describes what the COMPUTATION saw. Saying
    "all 2,000 rows" when 3,188 matched is true of the computation and
    misleading about the data."""
    complete = ComputeResult(
        op="mean",
        column="v",
        group_by=[],
        table=[{"mean": 1.0}],
        rows_input=2000,
        rows_used=2000,
    )
    line = coverage_line(complete, rows_available=3188, truncated=True)
    assert "3,188" in line and "capped" in line
    assert "all 2,000 rows" not in line


def test_coverage_is_plain_when_nothing_was_capped() -> None:
    complete = ComputeResult(
        op="mean",
        column="v",
        group_by=[],
        table=[{"mean": 1.0}],
        rows_input=59,
        rows_used=59,
    )
    assert coverage_line(complete) == "Computed from all 59 rows."


def test_truncation_and_exclusion_are_both_reported() -> None:
    line = coverage_line(PARTIAL, rows_available=500, truncated=True)
    assert "500" in line and "NA" in line


async def test_truncation_reaches_the_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _patch_llm(monkeypatch, "The mean was 3,274,520.78 across 23 of 29 rows.")
    await write_answer("q", PARTIAL, RID, TITLE, rows_available=9999, truncated=True)
    assert "9,999" in captured["user_input"]
