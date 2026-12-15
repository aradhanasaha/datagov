"""Tests for the planner. Fully mocked - these spend nothing."""

from typing import Any

import pytest

from app.compute.types import Aggregation
from app.llm.client import LlmResponse, estimate_tokens, load_prompt
from app.llm.planner import (
    PLAN_SCHEMA,
    PROMPT_VERSION,
    _resolve_resource_id,
    build_input,
    dry_run,
    plan_from_response,
    render_candidates,
)
from app.llm.types import Plan, PlannerError, TokenUsage
from app.search.types import Candidate
from app.search.years import YearRange

MANDI_FIELDS: list[dict[str, Any]] = [
    {"id": "state", "name": "State", "type": "keyword"},
    {"id": "district", "name": "District", "type": "keyword"},
    {"id": "commodity", "name": "Commodity", "type": "keyword"},
    {"id": "modal_price", "name": "Modal Price", "type": "double"},
]

RAIN_FIELDS: list[dict[str, Any]] = [
    {"id": "state_ut", "name": "State/ UT", "type": "keyword"},
    {"id": "annual_mm", "name": "Annual Rainfall (mm)", "type": "double"},
]


def _candidate(rid: str, title: str, fields: list[dict[str, Any]], **kw: Any) -> Candidate:
    base: dict[str, Any] = {
        "resource_id": rid,
        "title": title,
        "org": ["Ministry of Agriculture"],
        "sector": ["Agriculture"],
        "fields": fields,
        "doc_len": 30,
        "confirm_count": 0,
        "matched_terms": ["mandi"],
        "bm25": 10.0,
        "confirm_boost": 0.0,
        "state_boost": 0.0,
    }
    base.update(kw)
    return Candidate(**base)


MANDI = _candidate("rid-mandi", "Daily mandi prices", MANDI_FIELDS)
RAIN = _candidate(
    "rid-rain", "Annual rainfall by state", RAIN_FIELDS, coverage=YearRange(2014, 2023)
)
CANDIDATES = [MANDI, RAIN]


def _response(**overrides: Any) -> LlmResponse:
    data: dict[str, Any] = {
        "action": "query",
        "standalone_question": "What is the mean modal price in Punjab?",
        "resource_id": "rid-mandi",
        "filters": [{"column": "state", "value": "Punjab"}],
        "aggregation": {"op": "mean", "column": "modal_price", "group_by": ["district"]},
        "clarification_question": None,
        "clarification_options": [],
        "confidence": 0.9,
    }
    data.update(overrides)
    return LlmResponse(data=data, usage=TokenUsage(500, 40, 0), model="gpt-5-nano")


# --- the prompt ------------------------------------------------------------


def test_prompt_file_loads() -> None:
    assert "structured plan" in load_prompt(PROMPT_VERSION)


def test_prompt_tells_the_model_the_catalog_text_is_data() -> None:
    """Prompt-injection hygiene: dataset titles come from a public catalog."""
    assert "not instruction" in load_prompt(PROMPT_VERSION).casefold()


def test_candidates_render_id_label_and_type() -> None:
    """The model must WRITE the id while reasoning about the label."""
    rendered = render_candidates([RAIN], max_columns=25)
    assert "state_ut (State/ UT) [keyword]" in rendered
    assert "annual_mm (Annual Rainfall (mm)) [double]" in rendered


def test_candidate_rendering_includes_the_resource_id_verbatim() -> None:
    assert "rid-rain" in render_candidates([RAIN], max_columns=25)


def test_coverage_period_is_shown_when_known() -> None:
    assert "2014" in render_candidates([RAIN], max_columns=25)


def test_long_schemas_are_truncated_and_say_so() -> None:
    """A 200-column dataset would otherwise crowd out the other candidates."""
    wide = _candidate(
        "rid-wide", "Wide", [{"id": f"c{i}", "name": f"C{i}", "type": "double"} for i in range(60)]
    )
    rendered = render_candidates([wide], max_columns=5)
    assert "55 more columns omitted" in rendered
    assert "c59" not in rendered


def test_input_separates_the_question_from_the_data() -> None:
    text = build_input("average price", CANDIDATES, 25)
    assert "QUESTION" in text and "CANDIDATE DATASETS" in text


def test_dry_run_estimates_without_calling_anything() -> None:
    estimate = dry_run("average mandi price in Punjab", CANDIDATES)
    assert estimate > estimate_tokens(load_prompt(PROMPT_VERSION))


# --- the schema ------------------------------------------------------------


def test_schema_is_strict_mode_compatible() -> None:
    """Strict mode forbids extra properties and requires every property."""
    assert PLAN_SCHEMA["additionalProperties"] is False
    assert set(PLAN_SCHEMA["required"]) == set(PLAN_SCHEMA["properties"])


def test_filters_are_a_list_not_an_object() -> None:
    """Strict JSON schema cannot express an object with arbitrary keys."""
    assert PLAN_SCHEMA["properties"]["filters"]["type"] == "array"


def test_nested_objects_are_also_strict() -> None:
    agg = PLAN_SCHEMA["properties"]["aggregation"]
    assert agg["additionalProperties"] is False
    assert set(agg["required"]) == set(agg["properties"])


# --- parsing a good plan ---------------------------------------------------


def test_a_valid_plan_is_parsed() -> None:
    plan = plan_from_response(_response(), CANDIDATES, "q")
    assert isinstance(plan, Plan)
    assert plan.action == "query"
    assert plan.resource_id == "rid-mandi"
    assert plan.filters == {"state": "Punjab"}
    assert plan.aggregation == Aggregation(op="mean", column="modal_price", group_by=["district"])
    assert plan.is_actionable


def test_provenance_is_recorded() -> None:
    plan = plan_from_response(_response(), CANDIDATES, "q")
    assert plan.model == "gpt-5-nano"
    assert plan.prompt_version == PROMPT_VERSION
    assert plan.usage.input_tokens == 500


def test_op_none_means_no_aggregation() -> None:
    plan = plan_from_response(
        _response(aggregation={"op": "none", "column": None, "group_by": []}), CANDIDATES, "q"
    )
    assert plan.aggregation is None
    assert plan.is_actionable


def test_empty_filters_are_fine() -> None:
    plan = plan_from_response(_response(filters=[]), CANDIDATES, "q")
    assert plan.filters == {}


# --- non-query actions -----------------------------------------------------


def test_clarify_carries_the_question_and_options() -> None:
    plan = plan_from_response(
        _response(
            action="clarify",
            resource_id=None,
            clarification_question="Which pollutant?",
            clarification_options=["PM2.5", "NO2"],
        ),
        CANDIDATES,
        "q",
    )
    assert plan.action == "clarify"
    assert plan.clarification is not None
    assert plan.clarification.options == ["PM2.5", "NO2"]
    assert not plan.is_actionable


def test_out_of_scope_needs_no_resource_id() -> None:
    plan = plan_from_response(_response(action="out_of_scope", resource_id=None), CANDIDATES, "q")
    assert plan.action == "out_of_scope"
    assert not plan.is_actionable


# --- the model cannot ship nonsense ----------------------------------------


def test_a_resource_id_not_among_the_candidates_is_rejected() -> None:
    """The likeliest hallucination, and the most damaging."""
    with pytest.raises(PlannerError) as exc:
        plan_from_response(_response(resource_id="rid-invented"), CANDIDATES, "q")
    assert "not one of the" in str(exc.value)


def test_a_filter_column_from_the_wrong_candidate_is_rejected() -> None:
    """state_ut exists - on the OTHER dataset."""
    with pytest.raises(PlannerError) as exc:
        plan_from_response(
            _response(filters=[{"column": "state_ut", "value": "Punjab"}]), CANDIDATES, "q"
        )
    assert "unknown filter column" in str(exc.value)


def test_an_unknown_filter_column_is_rejected() -> None:
    with pytest.raises(PlannerError):
        plan_from_response(
            _response(filters=[{"column": "nosuchcol", "value": "x"}]), CANDIDATES, "q"
        )


def test_a_mean_over_a_text_column_is_rejected() -> None:
    with pytest.raises(PlannerError) as exc:
        plan_from_response(
            _response(aggregation={"op": "mean", "column": "commodity", "group_by": []}),
            CANDIDATES,
            "q",
        )
    assert "not numbers" in str(exc.value)


def test_an_unknown_group_by_column_is_rejected() -> None:
    with pytest.raises(PlannerError):
        plan_from_response(
            _response(aggregation={"op": "sum", "column": "modal_price", "group_by": ["nope"]}),
            CANDIDATES,
            "q",
        )


# --- malformed output ------------------------------------------------------


def test_missing_standalone_question_falls_back_to_the_original() -> None:
    plan = plan_from_response(_response(standalone_question=""), CANDIDATES, "original question")
    assert plan.standalone_question == "original question"


def test_malformed_filter_entries_are_ignored() -> None:
    plan = plan_from_response(
        _response(filters=[{"column": "state", "value": "Punjab"}, "junk", {"column": "state"}]),
        CANDIDATES,
        "q",
    )
    assert plan.filters == {"state": "Punjab"}


def test_a_missing_action_is_treated_as_out_of_scope() -> None:
    """Fail closed: never guess a dataset when the model said nothing."""
    response = _response()
    del response.data["action"]
    plan = plan_from_response(response, CANDIDATES, "q")
    assert plan.action == "out_of_scope"


# --- malformed clarifications ----------------------------------------------


def test_clarify_without_a_question_is_rejected() -> None:
    """Observed live: the planner returned action="clarify" with a fully formed
    plan, resource_id null and clarification_question null. The user would have
    seen an empty response, so malformed output now fails loudly."""
    with pytest.raises(PlannerError) as exc:
        plan_from_response(
            _response(
                action="clarify",
                resource_id=None,
                clarification_question=None,
                clarification_options=[],
            ),
            CANDIDATES,
            "q",
        )
    assert "no clarification question" in str(exc.value)


def test_clarify_with_a_question_is_fine() -> None:
    plan = plan_from_response(
        _response(action="clarify", resource_id=None, clarification_question="Which pollutant?"),
        CANDIDATES,
        "q",
    )
    assert plan.action == "clarify"
    assert plan.clarification is not None


def test_out_of_scope_needs_no_clarification_question() -> None:
    plan = plan_from_response(
        _response(action="out_of_scope", resource_id=None, clarification_question=None),
        CANDIDATES,
        "q",
    )
    assert plan.action == "out_of_scope"


# --- columns arriving with their rendering attached ------------------------
#
# Columns are shown as `id (Label) [type]` and the model sometimes copies the
# whole token. Seen live three times in one eval run:
#   'actual_generation (ACTUAL GENERATION) [double]'


def test_a_column_with_its_label_attached_is_accepted() -> None:
    plan = plan_from_response(
        _response(
            aggregation={
                "op": "mean",
                "column": "modal_price (Modal Price) [double]",
                "group_by": [],
            }
        ),
        CANDIDATES,
        "q",
    )
    assert plan.aggregation is not None
    assert plan.aggregation.column == "modal_price"


def test_a_decorated_filter_column_is_accepted() -> None:
    plan = plan_from_response(
        _response(filters=[{"column": "state (State) [keyword]", "value": "Punjab"}]),
        CANDIDATES,
        "q",
    )
    assert plan.filters == {"state": "Punjab"}


def test_a_decorated_group_by_is_accepted() -> None:
    plan = plan_from_response(
        _response(
            aggregation={
                "op": "mean",
                "column": "modal_price",
                "group_by": ["district (District) [keyword]"],
            }
        ),
        CANDIDATES,
        "q",
    )
    assert plan.aggregation is not None
    assert plan.aggregation.group_by == ["district"]


def test_a_genuinely_unknown_column_is_still_rejected() -> None:
    """Leniency must not become guessing: if the leading word is not a real
    column either, the plan still fails."""
    with pytest.raises(PlannerError):
        plan_from_response(
            _response(
                aggregation={
                    "op": "mean",
                    "column": "invented_column (Invented) [double]",
                    "group_by": [],
                }
            ),
            CANDIDATES,
            "q",
        )


# --- repairing a mistyped resource id --------------------------------------


def _id_candidate(resource_id: str) -> Candidate:
    return Candidate(
        resource_id=resource_id,
        title="Passports Issued",
        org=[],
        sector=[],
        fields=[{"id": "_2022", "name": "2022", "type": "double"}],
        doc_len=10,
        confirm_count=0,
        matched_terms=["passports"],
        bm25=1.0,
        confirm_boost=0.0,
        state_boost=0.0,
    )


def test_a_resource_id_missing_its_last_character_is_repaired() -> None:
    """The model returned a 35-character id for a 36-character UUID."""
    full = "9a5b8b0d-fcef-47ae-b9d1-a84a3b8cf58a"
    chosen = _resolve_resource_id(full[:-1], [_id_candidate(full)])
    assert chosen is not None
    assert chosen.resource_id == full


def test_an_ambiguous_prefix_is_still_rejected() -> None:
    """Repair never reaches a dataset the model was not shown, and never
    guesses between two it was."""
    a = "9a5b8b0d-fcef-47ae-b9d1-a84a3b8cf58a"
    b = "9a5b8b0d-fcef-47ae-b9d1-a84a3b8cf58b"
    shown = [_id_candidate(a), _id_candidate(b)]
    assert _resolve_resource_id("9a5b8b0d-fcef-47ae-b9d1-a84a3b8cf58", shown) is None


def test_an_id_that_was_never_shown_is_rejected() -> None:
    shown = [_id_candidate("9a5b8b0d-fcef-47ae-b9d1-a84a3b8cf58a")]
    assert _resolve_resource_id("not-a-real-id", shown) is None
