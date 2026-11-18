"""Tests for schema validation.

The point of this module: data.gov.in answers an unknown filter column with
HTTP 200 and zero rows, so without a pre-flight check a typo is
indistinguishable from "no data matched".
"""

import pytest

from app.ogd_client.validate import (
    DatasetSchema,
    InvalidColumnError,
    schema_from_fields,
    validate_request,
)

MANDI_FIELDS = [
    {"id": "state", "name": "State", "type": "keyword"},
    {"id": "district", "name": "District", "type": "keyword"},
    {"id": "commodity", "name": "Commodity", "type": "keyword"},
    {"id": "modal_price", "name": "Modal Price", "type": "double"},
    {"id": "arrival_date", "name": "Arrival Date", "type": "date"},
]


def _schema() -> DatasetSchema:
    return schema_from_fields("abc-123", "Mandi prices", MANDI_FIELDS)


# --- building the schema ---------------------------------------------------


def test_schema_keys_on_column_id_not_display_name() -> None:
    """Rows come back keyed by id; the label is only for humans."""
    s = _schema()
    assert "modal_price" in s.column_types
    assert "Modal Price" not in s.column_types
    assert s.display_names["modal_price"] == "Modal Price"


def test_schema_records_column_types() -> None:
    assert _schema().column_types["modal_price"] == "double"


def test_schema_falls_back_to_id_when_no_name() -> None:
    s = schema_from_fields("x", "t", [{"id": "rainfall_mm", "type": "double"}])
    assert s.display_names["rainfall_mm"] == "rainfall_mm"


def test_schema_skips_malformed_entries() -> None:
    s = schema_from_fields("x", "t", [{"id": "ok"}, "junk", {}, {"name": "  "}, None])
    assert s.column_ids == ["ok"]


def test_schema_tolerates_no_fields() -> None:
    assert schema_from_fields("x", "t", []).column_ids == []


# --- validation ------------------------------------------------------------


def test_valid_filters_pass() -> None:
    validate_request(_schema(), filters={"state": "Punjab", "commodity": "Maize"})


def test_no_filters_and_no_fields_is_fine() -> None:
    validate_request(_schema())


def test_unknown_filter_column_is_rejected() -> None:
    with pytest.raises(InvalidColumnError) as exc:
        validate_request(_schema(), filters={"nosuchcol": "x"})
    assert "nosuchcol" in str(exc.value)


def test_rejection_lists_the_available_columns() -> None:
    """An actionable message, since the API itself gives none."""
    with pytest.raises(InvalidColumnError) as exc:
        validate_request(_schema(), filters={"nosuchcol": "x"})
    message = str(exc.value)
    assert "available columns" in message
    for column in ("state", "district", "commodity", "modal_price"):
        assert column in message


def test_near_miss_gets_a_suggestion() -> None:
    """The real trap: a national dataset's column is `state_ut`, not `state`."""
    schema = schema_from_fields("x", "t", [{"id": "state_ut", "name": "State/ UT"}])
    with pytest.raises(InvalidColumnError) as exc:
        validate_request(schema, filters={"state": "West Bengal"})
    assert "did you mean" in str(exc.value)
    assert "state_ut" in str(exc.value)


def test_suggestion_can_match_on_the_display_label() -> None:
    schema = schema_from_fields("x", "t", [{"id": "col_a", "name": "Modal Price"}])
    with pytest.raises(InvalidColumnError) as exc:
        validate_request(schema, filters={"modalprice": "1"})
    assert "col_a" in str(exc.value)


def test_unknown_field_selection_is_rejected() -> None:
    with pytest.raises(InvalidColumnError) as exc:
        validate_request(_schema(), fields=["state", "not_a_column"])
    assert "not_a_column" in str(exc.value)
    assert "field" in str(exc.value)


def test_every_unknown_name_is_reported_not_just_the_first() -> None:
    with pytest.raises(InvalidColumnError) as exc:
        validate_request(_schema(), filters={"bad_one": "x", "bad_two": "y"})
    assert "bad_one" in str(exc.value) and "bad_two" in str(exc.value)


def test_validation_is_case_sensitive() -> None:
    """Column ids come from the API verbatim; guessing at case would be a
    different silent failure."""
    with pytest.raises(InvalidColumnError):
        validate_request(_schema(), filters={"State": "Punjab"})


def test_describe_shows_both_id_and_label() -> None:
    assert _schema().describe("modal_price") == "modal_price (Modal Price)"


# --- suggestion quality ----------------------------------------------------
#
# API plumbing is valid to filter on but useless to recommend. Listing
# document_id among a dataset's numeric columns is noise.

PLUMBING_FIELDS = [
    {"id": "document_id", "name": "document_id", "type": "double"},
    {"id": "resource_uuid", "name": "resource_uuid", "type": "keyword"},
    {"id": "_sl_no_", "name": "Sl. No.", "type": "double"},
    {"id": "state", "name": "State", "type": "keyword"},
    {"id": "meters", "name": "Meters", "type": "double"},
]


def test_plumbing_is_hidden_from_suggestions() -> None:
    schema = schema_from_fields("x", "t", PLUMBING_FIELDS)
    assert schema.suggestable_columns == ["meters", "state"]


def test_plumbing_is_still_a_valid_column() -> None:
    """Hidden from advice, never rejected."""
    schema = schema_from_fields("x", "t", PLUMBING_FIELDS)
    validate_request(schema, filters={"document_id": "7"})
    assert "document_id" in schema.column_ids


def test_the_available_columns_message_omits_plumbing() -> None:
    schema = schema_from_fields("x", "t", PLUMBING_FIELDS)
    with pytest.raises(InvalidColumnError) as exc:
        validate_request(schema, filters={"nosuchcol": "x"})
    message = str(exc.value)
    assert "meters" in message and "state" in message
    assert "document_id" not in message
    assert "resource_uuid" not in message


def test_suggestions_fall_back_when_every_column_is_plumbing() -> None:
    """An empty list would be worse guidance than a noisy one."""
    schema = schema_from_fields("x", "t", PLUMBING_FIELDS[:3])
    assert schema.suggestable_columns == schema.column_ids


def test_a_near_miss_on_a_plumbing_column_is_still_suggested() -> None:
    """If someone typos a plumbing column, naming it is helpful."""
    schema = schema_from_fields("x", "t", PLUMBING_FIELDS)
    with pytest.raises(InvalidColumnError) as exc:
        validate_request(schema, filters={"documentid": "7"})
    assert "document_id" in str(exc.value)
