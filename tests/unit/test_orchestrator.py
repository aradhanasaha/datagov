"""Tests for the orchestrator's pure parts. No database, no network, no model."""

from typing import Any

from app.llm.planner import build_input, render_previous
from app.llm.types import PreviousTurn, TokenUsage
from app.orchestrator.history import previous_turn
from app.orchestrator.service import _combine, _total_usage, search_terms
from app.search.types import Candidate

FIELDS: list[dict[str, Any]] = [
    {"id": "state", "name": "State", "type": "keyword"},
    {"id": "annual_mm", "name": "Annual Rainfall (mm)", "type": "double"},
]


def _candidate(rid: str, title: str = "Rainfall by state") -> Candidate:
    return Candidate(
        resource_id=rid,
        title=title,
        org=["IMD"],
        sector=["rainfall"],
        fields=FIELDS,
        doc_len=20,
        confirm_count=0,
        matched_terms=["rainfall"],
        bm25=5.0,
        confirm_boost=0.0,
        state_boost=0.0,
    )


PREVIOUS = PreviousTurn(
    resource_id="rid-rain",
    title="Annual rainfall by state",
    question="What was the annual rainfall in West Bengal?",
    filters={"state": "West Bengal"},
    aggregation={"op": "mean", "column": "annual_mm", "group_by": []},
)


# --- deriving search terms -------------------------------------------------


def test_filler_is_stripped_from_a_question() -> None:
    assert "rainfall" in search_terms("What is the average rainfall data for Punjab?")


def test_stopwords_do_not_survive() -> None:
    terms = search_terms("show me the rainfall data")
    assert "show" not in terms and "the" not in terms and "data" not in terms


def test_punctuation_is_removed() -> None:
    assert "rainfall" in search_terms("rainfall, please!")


def test_an_all_filler_question_keeps_its_words() -> None:
    """Returning nothing would make search find nothing at all."""
    assert search_terms("show me the data") != []


# --- carrying the previous dataset forward ---------------------------------


def test_the_previous_dataset_is_added_when_search_missed_it() -> None:
    """A follow-up has no topic words, so search cannot surface it."""
    combined = _combine(PREVIOUS, [_candidate("rid-other")])
    assert combined[0].resource_id == "rid-rain"
    assert len(combined) == 2


def test_it_is_not_added_twice_when_search_already_found_it() -> None:
    combined = _combine(PREVIOUS, [_candidate("rid-rain"), _candidate("rid-other")])
    assert [c.resource_id for c in combined] == ["rid-rain", "rid-other"]


def test_nothing_is_added_on_a_first_turn() -> None:
    candidates = [_candidate("rid-other")]
    assert _combine(None, candidates) == candidates


def test_search_results_survive_alongside_the_carried_dataset() -> None:
    """Choice C: continuing is an option, not a forced outcome."""
    combined = _combine(PREVIOUS, [_candidate("a"), _candidate("b")])
    assert {c.resource_id for c in combined} == {"rid-rain", "a", "b"}


# --- what the planner is told ----------------------------------------------


def test_the_previous_plan_is_rendered_for_the_planner() -> None:
    text = render_previous(PREVIOUS)
    assert "PREVIOUS TURN" in text
    assert "rid-rain" in text
    assert "West Bengal" in text
    assert "mean(annual_mm)" in text


def test_nothing_is_rendered_on_a_first_turn() -> None:
    assert render_previous(None) == ""


def test_the_carried_dataset_is_labelled_in_the_candidate_list() -> None:
    """Otherwise the planner cannot tell which one it used last time."""
    combined = _combine(PREVIOUS, [_candidate("rid-other")])
    text = build_input("and for Odisha?", combined, 25, PREVIOUS)
    assert "[used in the previous turn]" in text
    assert text.index("PREVIOUS TURN") < text.index("QUESTION")


def test_a_first_turn_prompt_has_no_previous_block() -> None:
    text = build_input("rainfall in Punjab", [_candidate("a")], 25, None)
    assert "PREVIOUS TURN" not in text


# --- reading history -------------------------------------------------------


def test_the_last_dataset_backed_turn_is_found() -> None:
    history = [
        {"role": "user", "content": "rainfall?", "plan": None, "resource_id": None},
        {
            "role": "assistant",
            "content": "...",
            "plan": {
                "resource_id": "rid-rain",
                "dataset_title": "Rain",
                "standalone_question": "What was the rainfall?",
                "filters": {"state": "West Bengal"},
                "aggregation": {"op": "mean", "column": "annual_mm", "group_by": []},
            },
            "resource_id": "rid-rain",
        },
    ]
    previous = previous_turn(history)
    assert previous is not None
    assert previous.resource_id == "rid-rain"
    assert previous.filters == {"state": "West Bengal"}


def test_clarifications_are_skipped_when_looking_back() -> None:
    """A clarification chose no dataset, so there is nothing to carry."""
    history = [
        {
            "role": "assistant",
            "content": "...",
            "plan": {"resource_id": "rid-rain", "dataset_title": "Rain"},
            "resource_id": "rid-rain",
        },
        {
            "role": "assistant",
            "content": "which pollutant?",
            "plan": {"action": "clarify", "resource_id": None},
            "resource_id": None,
        },
    ]
    previous = previous_turn(history)
    assert previous is not None
    assert previous.resource_id == "rid-rain"


def test_no_history_means_no_previous_turn() -> None:
    assert previous_turn([]) is None


def test_history_without_any_dataset_means_no_previous_turn() -> None:
    assert (
        previous_turn([{"role": "user", "content": "hi", "plan": None, "resource_id": None}])
        is None
    )


# --- token accounting ------------------------------------------------------


def test_usage_from_both_calls_is_summed() -> None:
    """A turn costs a planner call plus an answerer call."""
    total = _total_usage(TokenUsage(100, 20, 5), TokenUsage(300, 40, 0))
    assert total.input_tokens == 400
    assert total.output_tokens == 60
    assert total.reasoning_tokens == 5


def test_summing_nothing_is_zero() -> None:
    assert _total_usage().total_tokens == 0


# --- operation words are not topic words -----------------------------------
#
# Relaxation keeps the RAREST term because rare usually means informative. But
# "compare" appears in 1 of 162,243 datasets, so a question ending
# "...compare with Karnataka?" had `compare` treated as its most valuable word
# and retrieved an unrelated health-indicators dataset containing it.


def test_question_words_are_stripped() -> None:
    assert search_terms("How does that compare with Karnataka?") == ["Karnataka"]


def test_calculation_words_are_stripped() -> None:
    """They belong to the planner's aggregation, not to retrieval."""
    terms = search_terms("What is the average modal price of onion in Maharashtra?")
    assert "average" not in terms
    assert "modal" in terms and "price" in terms


def test_comparison_words_are_stripped() -> None:
    for word in ("versus", "difference", "highest", "trend"):
        assert word not in search_terms(f"the {word} of rainfall")


def test_real_topic_words_survive() -> None:
    terms = search_terms("How much rainfall in West Bengal?")
    assert "rainfall" in terms


def test_a_question_of_pure_operation_words_still_returns_something() -> None:
    """Returning nothing would make search match nothing at all."""
    assert search_terms("what is the average?") != []


# --- the coverage floor in a turn ------------------------------------------


def test_an_unanswerable_result_is_not_answerable() -> None:
    """A turn built on below-floor candidates would be a confident wrong
    answer; the orchestrator must refuse before spending anything."""
    from app.search.types import SearchResult

    result = SearchResult(
        candidates=[_candidate("rid-noise")],
        terms_used=["like"],
        terms_dropped=["air", "quality", "delhi"],
        relaxation_level=3,
        total_matches=28,
        below_floor=True,
    )
    assert not result.is_answerable
    assert result.candidates  # still available as closest matches


def test_results_at_the_floor_remain_answerable() -> None:
    from app.search.types import SearchResult

    result = SearchResult(
        candidates=[_candidate("rid-good")],
        terms_used=["mandi", "price"],
        terms_dropped=["maharashtra"],
        relaxation_level=1,
        total_matches=1,
    )
    assert result.is_answerable
