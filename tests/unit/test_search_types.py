"""Tests for the search value types and the state-preference parsing."""

from app.search.service import _state_tsquery
from app.search.types import Candidate, SearchRequest, SearchResult


def _candidate(**overrides: object) -> Candidate:
    base: dict[str, object] = {
        "resource_id": "abc",
        "title": "Some dataset",
        "org": [],
        "sector": [],
        "fields": [],
        "doc_len": 30,
        "confirm_count": 0,
        "matched_terms": ["rainfall"],
        "bm25": 5.0,
        "confirm_boost": 0.0,
        "state_boost": 0.0,
    }
    base.update(overrides)
    return Candidate(**base)  # type: ignore[arg-type]


# --- Candidate -------------------------------------------------------------


def test_score_is_the_sum_of_its_three_parts() -> None:
    c = _candidate(bm25=5.8, confirm_boost=1.35, state_boost=1.5)
    assert c.score == 5.8 + 1.35 + 1.5


def test_score_components_stay_separately_visible() -> None:
    """Kept apart on purpose, so a surprising ranking can be explained rather
    than guessed at."""
    c = _candidate(bm25=5.8, confirm_boost=1.35, state_boost=1.5)
    assert (c.bm25, c.confirm_boost, c.state_boost) == (5.8, 1.35, 1.5)


# --- SearchResult ----------------------------------------------------------


def test_level_zero_is_an_exact_match() -> None:
    r = SearchResult(candidates=[_candidate()], terms_used=["rainfall"], relaxation_level=0)
    assert r.is_exact
    assert not r.is_empty


def test_any_relaxation_is_not_exact() -> None:
    r = SearchResult(
        candidates=[_candidate()],
        terms_used=["rainfall"],
        terms_dropped=["annual"],
        relaxation_level=1,
    )
    assert not r.is_exact


def test_dropped_terms_are_reported_so_the_caller_can_warn() -> None:
    """Showing degraded results silently is worse than showing none."""
    r = SearchResult(
        candidates=[_candidate()],
        terms_used=["subdivision", "rainfall"],
        terms_dropped=["annual"],
        relaxation_level=1,
        total_matches=13,
    )
    assert r.terms_dropped == ["annual"]
    assert r.total_matches == 13


def test_empty_result_defaults_are_safe() -> None:
    r = SearchResult()
    assert r.is_empty
    assert r.candidates == [] and r.terms_used == [] and r.terms_dropped == []


def test_two_results_do_not_share_mutable_defaults() -> None:
    a, b = SearchResult(), SearchResult()
    assert a.candidates is not b.candidates


# --- SearchRequest ---------------------------------------------------------


def test_request_defaults_to_no_state_preference() -> None:
    req = SearchRequest(topic_terms=["rainfall"])
    assert req.prefer_state is None
    assert req.limit == 5


# --- state preference parsing ----------------------------------------------


def test_multi_word_state_requires_both_words() -> None:
    assert _state_tsquery("West Bengal") == "west & bengal"


def test_state_parsing_is_case_insensitive() -> None:
    assert _state_tsquery("TAMIL NADU") == "tamil & nadu"


def test_punctuation_in_a_state_name_is_stripped() -> None:
    """A raw apostrophe or dot would be a tsquery syntax error."""
    assert _state_tsquery("Jammu & Kashmir") == "jammu & kashmir"
    assert _state_tsquery("A. & N. Islands") == "a & n & islands"


def test_no_state_preference_yields_none() -> None:
    assert _state_tsquery(None) is None
    assert _state_tsquery("") is None
    assert _state_tsquery("   ") is None
    assert _state_tsquery("!!!") is None
