"""Tests for the record -> row mapping.

The sample record is the real shape returned by GET /lists, trimmed.
"""

from datetime import UTC

from app.catalog.search_doc import build_search_doc, field_names, normalise_record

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
