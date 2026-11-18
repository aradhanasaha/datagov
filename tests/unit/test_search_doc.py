"""Tests for the record -> row mapping.

The sample record is the real shape returned by GET /lists, trimmed.
"""

from datetime import UTC

from app.catalog.search_doc import (
    build_search_doc,
    field_names,
    is_blocked_field,
    normalise_record,
)

SAMPLE = {
    "index_name": "50876343-1069-4d70-bb69-9a30172ed48c",
    "title": "State/ UT-wise Male Health Assistant at PHCs as on 31-03-2017",
    "desc": "State/ UT-wise Male Health Assistant at PHCs as on 31-03-2017",
    "created": 1521789177,
    "updated": 1543515042,
    "source": "data.gov.in",
    "org_type": "Central",
    "org": ["Ministry of Health and Family Welfare", "Department of Health and Family Welfare"],
    "sector": ["Health"],
    "status": 1,
    "field": [
        {"id": "state_ut", "name": "State/ UT", "type": "keyword"},
        {"id": "in_position___p_", "name": "In Position - [P]", "type": "double"},
        {"id": "_shortfall___r_p_", "name": "Shortfall - [R-P]", "type": "double"},
    ],
}


def test_field_names_prefers_human_readable_name() -> None:
    assert field_names(SAMPLE) == ["State/ UT", "In Position - [P]", "Shortfall - [R-P]"]


def test_field_names_falls_back_to_id_and_skips_junk() -> None:
    record = {"field": [{"id": "rainfall_mm"}, {"name": "  "}, "not-a-dict", {}]}
    assert field_names(record) == ["rainfall_mm"]


def test_search_doc_includes_field_names() -> None:
    doc = build_search_doc(SAMPLE)
    # Field names are the whole point: they add vocabulary the title lacks.
    assert "Shortfall - [R-P]" in doc
    assert "In Position - [P]" in doc


def test_search_doc_includes_org_and_sector() -> None:
    doc = build_search_doc(SAMPLE)
    assert "Ministry of Health and Family Welfare" in doc
    assert "Health" in doc
    assert "Central" in doc


def test_search_doc_deduplicates_identical_title_and_description() -> None:
    """Many records repeat the title verbatim as desc; counting it twice would
    double that text's term frequency for no reason."""
    doc = build_search_doc(SAMPLE)
    assert doc.count("Male Health Assistant at PHCs") == 1


def test_search_doc_excludes_field_ids() -> None:
    doc = build_search_doc(SAMPLE)
    assert "_shortfall___r_p_" not in doc


def test_normalise_record_maps_expected_columns() -> None:
    row = normalise_record(SAMPLE)
    assert row is not None
    assert row["resource_id"] == "50876343-1069-4d70-bb69-9a30172ed48c"
    assert row["title"].startswith("State/ UT-wise Male Health Assistant")
    assert row["org"] == [
        "Ministry of Health and Family Welfare",
        "Department of Health and Family Welfare",
    ]
    assert row["sector"] == ["Health"]
    assert len(row["fields"]) == 3
    assert "doc_len" not in row  # Postgres generates it
    assert "search_vec" not in row


def test_normalise_record_converts_epoch_timestamps() -> None:
    row = normalise_record(SAMPLE)
    assert row is not None
    created = row["created_at_src"]
    assert created is not None
    assert created.tzinfo == UTC
    assert created.year == 2018


def test_normalise_record_handles_nested_org_lists() -> None:
    record = dict(SAMPLE, org=[["Ministry A", ["Dept B"]], "Unit C"])
    row = normalise_record(record)
    assert row is not None
    assert row["org"] == ["Ministry A", "Dept B", "Unit C"]


def test_normalise_record_rejects_rows_without_an_id() -> None:
    assert normalise_record(dict(SAMPLE, index_name="")) is None
    assert normalise_record({k: v for k, v in SAMPLE.items() if k != "index_name"}) is None


def test_normalise_record_rejects_rows_without_a_title() -> None:
    assert normalise_record(dict(SAMPLE, title="   ")) is None


def test_normalise_record_tolerates_missing_optional_fields() -> None:
    row = normalise_record({"index_name": "abc", "title": "Rainfall"})
    assert row is not None
    assert row["description"] is None
    assert row["org"] == []
    assert row["fields"] == []
    assert row["created_at_src"] is None
    assert row["search_doc"] == "Rainfall"


def test_normalise_record_survives_a_bad_timestamp() -> None:
    row = normalise_record(dict(SAMPLE, created="not-a-number"))
    assert row is not None
    assert row["created_at_src"] is None


# --- field-name blocklist -------------------------------------------------
#
# data.gov.in adds document_id and resource_uuid to ~98% of resources. Left in
# search_doc they put the lexemes "document", "id", "resource" and "uuid" in
# nearly every document, which destroys stage-A index selectivity.


def test_plumbing_field_names_are_dropped_from_search_doc() -> None:
    record = {
        "index_name": "x",
        "title": "Decisions Challenged Before the High Courts",
        "field": [
            {"id": "document_id", "name": "document_id", "type": "double"},
            {"id": "year", "name": "Year", "type": "keyword"},
            {"id": "resource_uuid", "name": "resource_uuid", "type": "keyword"},
        ],
    }
    assert field_names(record) == ["Year"]
    doc = build_search_doc(record)
    assert "document_id" not in doc
    assert "resource_uuid" not in doc
    assert "Year" in doc


def test_serial_number_variants_are_all_blocked() -> None:
    for name in ["Sl. No.", "Sl.No.", "sl_no", "S. No.", "Sr. No.", "SERIAL NO", "Serial Number"]:
        assert is_blocked_field(name), name


def test_blocklist_matches_whole_names_not_substrings() -> None:
    """The safety rule: a real column must survive even if a blocked name is
    a substring of it, or it is a substring of a blocked name."""
    for name in [
        "Document Type",
        "Document ID Issued By",
        "Resource Allocation",
        "Snowfall",
        "No. of Questions asked",
        "Snoqualmie Station",
    ]:
        assert not is_blocked_field(name), name


def test_real_vocabulary_is_never_blocked() -> None:
    for name in ["State/UT", "Year", "Subject", "district_name", "state_name", "Commodity"]:
        assert not is_blocked_field(name), name


def test_blocked_fields_are_still_stored_in_the_fields_column() -> None:
    """Only the search text is filtered. The full schema is kept, because
    querying /resource/{id} may need those columns."""
    record = {
        "index_name": "x",
        "title": "Some dataset",
        "field": [
            {"id": "document_id", "name": "document_id", "type": "double"},
            {"id": "year", "name": "Year", "type": "keyword"},
        ],
    }
    row = normalise_record(record)
    assert row is not None
    assert len(row["fields"]) == 2
    assert {f["id"] for f in row["fields"]} == {"document_id", "year"}
    assert "document_id" not in row["search_doc"]


# --- shape inconsistency in the live catalog -------------------------------
#
# org_type is a plain string on ~1499 of every 1500 records and a one-element
# list on the rest. Passing the raw value into a Text column aborted a full
# sync after 186 pages (93,000 records).


def test_org_type_may_arrive_as_a_list() -> None:
    row = normalise_record(dict(SAMPLE, org_type=["Central"]))
    assert row is not None
    assert row["org_type"] == "Central"


def test_source_may_arrive_as_a_list() -> None:
    row = normalise_record(dict(SAMPLE, source=["data.gov.in"]))
    assert row is not None
    assert row["source"] == "data.gov.in"


def test_single_value_columns_are_never_lists() -> None:
    """Whatever shape the API sends, these columns must be str or None:
    they are Text columns and asyncpg rejects a list outright."""
    for variant in [
        {"org_type": ["Central"], "source": ["data.gov.in"]},
        {"org_type": [["State"]], "source": None},
        {"org_type": "", "source": ""},
        {"org_type": [], "source": []},
    ]:
        row = normalise_record(dict(SAMPLE, **variant))
        assert row is not None
        assert isinstance(row["org_type"], str | type(None)), variant
        assert isinstance(row["source"], str | type(None)), variant


def test_nested_org_type_list_is_flattened() -> None:
    row = normalise_record(dict(SAMPLE, org_type=[["State"], "Ignored"]))
    assert row is not None
    assert row["org_type"] == "State"
