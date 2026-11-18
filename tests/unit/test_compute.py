"""Tests for the compute service.

The dirty values below are real patterns measured on data.gov.in: columns
declared `double` that hold 'NA', '0' as a string, and nulls.
"""

import pytest

from app.compute.service import compute, validate_aggregation
from app.compute.types import Aggregation, ComputeResult, InvalidAggregationError
from app.ogd_client.validate import schema_from_fields

FIELDS = [
    {"id": "state", "name": "State", "type": "keyword"},
    {"id": "district", "name": "District", "type": "keyword"},
    {"id": "meters", "name": "Meters Installed", "type": "double"},
    {"id": "cost", "name": "Cost", "type": "double"},
    {"id": "arrival_date", "name": "Arrival Date", "type": "date"},
]

SCHEMA = schema_from_fields("res-1", "Smart metering", FIELDS)

CLEAN = [
    {"state": "Punjab", "district": "Amritsar", "meters": 100, "cost": 10},
    {"state": "Punjab", "district": "Ludhiana", "meters": 200, "cost": 20},
    {"state": "Kerala", "district": "Kochi", "meters": 300, "cost": 30},
]

# Real shapes: 'NA' means not available; '0' is a number written as text.
DIRTY = [
    {"state": "Punjab", "meters": 100},
    {"state": "Punjab", "meters": "NA"},
    {"state": "Punjab", "meters": "0"},
    {"state": "Kerala", "meters": 400},
    {"state": "Kerala", "meters": None},
]


# --- validation, before any rows are fetched -------------------------------


def test_numeric_operation_on_a_text_column_is_rejected() -> None:
    with pytest.raises(InvalidAggregationError) as exc:
        validate_aggregation(SCHEMA, Aggregation(op="mean", column="state"))
    assert "not numbers" in str(exc.value)


def test_rejection_names_the_numeric_columns_available() -> None:
    with pytest.raises(InvalidAggregationError) as exc:
        validate_aggregation(SCHEMA, Aggregation(op="sum", column="state"))
    assert "meters" in str(exc.value) and "cost" in str(exc.value)


def test_unknown_column_is_rejected() -> None:
    with pytest.raises(InvalidAggregationError) as exc:
        validate_aggregation(SCHEMA, Aggregation(op="sum", column="nosuchcol"))
    assert "available columns" in str(exc.value)


def test_unknown_group_by_column_is_rejected() -> None:
    with pytest.raises(InvalidAggregationError):
        validate_aggregation(SCHEMA, Aggregation(op="sum", column="meters", group_by=["nope"]))


def test_unknown_operation_is_rejected() -> None:
    with pytest.raises(InvalidAggregationError) as exc:
        validate_aggregation(SCHEMA, Aggregation(op="median", column="meters"))  # type: ignore[arg-type]
    assert "supported" in str(exc.value)


def test_numeric_operation_without_a_column_is_rejected() -> None:
    with pytest.raises(InvalidAggregationError):
        validate_aggregation(SCHEMA, Aggregation(op="mean"))


def test_min_max_on_a_date_column_is_rejected_for_now() -> None:
    """Dates arrive as '18/11/2026' strings; parsing them is a separate
    decision, so they are not silently mis-ordered."""
    with pytest.raises(InvalidAggregationError):
        validate_aggregation(SCHEMA, Aggregation(op="max", column="arrival_date"))


def test_count_needs_no_column() -> None:
    validate_aggregation(SCHEMA, Aggregation(op="count"))


def test_count_is_allowed_on_a_text_column() -> None:
    """Counting non-numeric values is meaningful."""
    validate_aggregation(SCHEMA, Aggregation(op="count", column="state"))


# --- the arithmetic --------------------------------------------------------


def test_sum_over_clean_rows() -> None:
    r = compute(CLEAN, SCHEMA, Aggregation(op="sum", column="meters"))
    assert r.table == [{"sum": 600.0}]
    assert r.is_complete


def test_mean_min_max_over_clean_rows() -> None:
    assert compute(CLEAN, SCHEMA, Aggregation(op="mean", column="meters")).table[0]["mean"] == 200.0
    assert compute(CLEAN, SCHEMA, Aggregation(op="min", column="meters")).table[0]["min"] == 100.0
    assert compute(CLEAN, SCHEMA, Aggregation(op="max", column="meters")).table[0]["max"] == 300.0


def test_count_without_a_column_counts_rows() -> None:
    r = compute(CLEAN, SCHEMA, Aggregation(op="count"))
    assert r.table == [{"count": 3}]


def test_group_by_splits_the_result() -> None:
    r = compute(CLEAN, SCHEMA, Aggregation(op="sum", column="meters", group_by=["state"]))
    by_state = {row["state"]: row["sum"] for row in r.table}
    assert by_state == {"Kerala": 300.0, "Punjab": 300.0}


def test_group_by_results_are_ordered_deterministically() -> None:
    r = compute(CLEAN, SCHEMA, Aggregation(op="sum", column="meters", group_by=["state"]))
    assert [row["state"] for row in r.table] == ["Kerala", "Punjab"]


# --- the honesty requirement -----------------------------------------------


def test_unusable_values_are_excluded_and_counted() -> None:
    """'NA' is not a number. It must not silently shrink the denominator."""
    r = compute(DIRTY, SCHEMA, Aggregation(op="mean", column="meters"))
    assert r.rows_input == 5
    assert r.rows_used == 3  # 100, '0' -> 0, 400
    assert r.rows_excluded == 2  # 'NA' and None
    assert not r.is_complete


def test_a_numeric_string_is_usable_but_not_available_is_not() -> None:
    """'0' means zero; 'NA' means no value. They must be treated differently."""
    r = compute(DIRTY, SCHEMA, Aggregation(op="sum", column="meters"))
    assert r.table[0]["sum"] == 500.0  # 100 + 0 + 400
    assert "NA" in r.excluded_values


def test_excluded_values_are_reported_so_the_data_problem_is_visible() -> None:
    r = compute(DIRTY, SCHEMA, Aggregation(op="mean", column="meters"))
    assert "NA" in r.excluded_values
    assert "null" in r.excluded_values


def test_a_note_states_the_exclusion_in_words() -> None:
    r = compute(DIRTY, SCHEMA, Aggregation(op="mean", column="meters"))
    assert any("2 of 5 rows excluded" in note for note in r.notes)


def test_coverage_phrase_is_quotable_in_an_answer() -> None:
    assert compute(DIRTY, SCHEMA, Aggregation(op="mean", column="meters")).coverage == (
        "3 of 5 rows"
    )
    assert compute(CLEAN, SCHEMA, Aggregation(op="mean", column="meters")).coverage == (
        "all 3 rows"
    )


def test_per_group_counts_expose_uneven_coverage() -> None:
    """A single total would hide that Punjab's figure rests on 2 rows while
    Kerala's rests on 1."""
    r = compute(DIRTY, SCHEMA, Aggregation(op="mean", column="meters", group_by=["state"]))
    by_state = {row["state"]: row for row in r.table}
    assert by_state["Punjab"]["rows_used"] == 2
    assert by_state["Punjab"]["rows_excluded"] == 1
    assert by_state["Kerala"]["rows_used"] == 1
    assert by_state["Kerala"]["rows_excluded"] == 1


def test_a_group_with_no_usable_values_reports_none_not_zero() -> None:
    """Zero would be a claim about the data. None is the absence of one."""
    rows = [{"state": "Goa", "meters": "NA"}, {"state": "Punjab", "meters": 5}]
    r = compute(rows, SCHEMA, Aggregation(op="mean", column="meters", group_by=["state"]))
    by_state = {row["state"]: row for row in r.table}
    assert by_state["Goa"]["mean"] is None
    assert by_state["Goa"]["rows_used"] == 0


def test_a_column_with_no_usable_values_says_so() -> None:
    rows = [{"state": "Goa", "meters": "NA"}, {"state": "Punjab", "meters": None}]
    r = compute(rows, SCHEMA, Aggregation(op="mean", column="meters"))
    assert r.table == []
    assert r.rows_used == 0
    assert any("no usable numbers" in note for note in r.notes)


def test_count_of_a_column_excludes_nulls_and_says_so() -> None:
    r = compute(DIRTY, SCHEMA, Aggregation(op="count", column="meters"))
    assert r.rows_excluded == 1  # the None; 'NA' is still a value to count
    assert any("null" in note for note in r.notes)


# --- edges -----------------------------------------------------------------


def test_no_rows_returns_an_empty_result_not_an_error() -> None:
    r = compute([], SCHEMA, Aggregation(op="mean", column="meters"))
    assert isinstance(r, ComputeResult)
    assert r.table == []
    assert r.coverage == "no rows"


def test_a_column_promised_by_the_schema_but_absent_from_rows_fails_loudly() -> None:
    rows = [{"state": "Punjab"}]
    with pytest.raises(InvalidAggregationError) as exc:
        compute(rows, SCHEMA, Aggregation(op="sum", column="meters"))
    assert "absent from the fetched rows" in str(exc.value)


def test_compute_validates_before_touching_the_rows() -> None:
    with pytest.raises(InvalidAggregationError):
        compute(CLEAN, SCHEMA, Aggregation(op="mean", column="state"))


def test_grouping_by_two_columns() -> None:
    r = compute(
        CLEAN, SCHEMA, Aggregation(op="sum", column="meters", group_by=["state", "district"])
    )
    assert len(r.table) == 3
    assert all("state" in row and "district" in row for row in r.table)


def test_numeric_column_hint_omits_api_plumbing() -> None:
    """document_id is declared `double` but is always null - valid to use,
    useless to recommend."""
    fields = [
        {"id": "document_id", "name": "document_id", "type": "double"},
        {"id": "state", "name": "State", "type": "keyword"},
        {"id": "meters", "name": "Meters", "type": "double"},
    ]
    schema = schema_from_fields("x", "t", fields)
    with pytest.raises(InvalidAggregationError) as exc:
        validate_aggregation(schema, Aggregation(op="mean", column="state"))
    message = str(exc.value)
    assert "meters" in message
    assert "document_id" not in message


def test_aggregating_a_plumbing_column_is_still_allowed() -> None:
    fields = [{"id": "document_id", "name": "document_id", "type": "double"}]
    schema = schema_from_fields("x", "t", fields)
    validate_aggregation(schema, Aggregation(op="sum", column="document_id"))
