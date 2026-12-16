"""The chat orchestration layer, and the constraints that keep it contained.

These tests are mostly about what the COL is NOT allowed to do. The feature is
one LLM call that proposes different search words when deterministic retrieval
failed, and the risk it carries is that it quietly becomes the thing that
decides which dataset wins. Each constraint below is one of the walls.

No LLM is called: `rewrite_query` is stubbed everywhere.
"""

from typing import Any

import pytest

from app.config import Settings
from app.llm.col import MAX_TERMS, Rewrite
from app.llm.types import PlannerError, TokenUsage
from app.orchestrator.service import _is_better, _maybe_rewrite
from app.search.assess import WEAK_MAX_MATCHES, WEAK_MIN_DROPPED, assess
from app.search.types import Candidate, SearchResult


def _candidate(resource_id: str = "rid-1", matched: int = 3) -> Candidate:
    return Candidate(
        resource_id=resource_id,
        title="Some dataset",
        org=[],
        sector=[],
        fields=[],
        doc_len=40,
        confirm_count=0,
        matched_terms=["a"] * matched,
        bm25=5.0,
        confirm_boost=0.0,
        state_boost=0.0,
    )


def _result(
    candidates: int = 3,
    used: int = 3,
    dropped: int = 0,
    level: int | None = None,
    matches: int = 20,
    below_floor: bool = False,
) -> SearchResult:
    """A search result. `level` defaults to `dropped`, because that is the
    invariant the real relaxation holds: the level IS how many terms it gave
    up. A fixture that dropped three terms at level 0 describes nothing that
    search can produce, and tests built on it assert the wrong thing."""
    return SearchResult(
        candidates=[_candidate(f"rid-{i}") for i in range(candidates)],
        terms_used=["w"] * used,
        terms_dropped=["d"] * dropped,
        relaxation_level=dropped if level is None else level,
        total_matches=matches,
        below_floor=below_floor,
    )


# --- the verdict -----------------------------------------------------------


def test_nothing_at_all_is_empty() -> None:
    assert assess(_result(candidates=0), 3).verdict == "empty"


def test_below_the_coverage_floor_is_empty() -> None:
    """Already the signal the orchestrator refuses to plan on."""
    assert assess(_result(below_floor=True), 3).verdict == "empty"


def test_a_healthy_search_is_confident() -> None:
    assert assess(_result(), 3).verdict == "confident"


def test_weak_needs_both_halves() -> None:
    """Either signal alone describes searches that worked.

    30 of 40 eval questions dropped at least one term, and 31 of 40 found
    their dataset. Dropping terms is normal; dropping terms AND matching
    almost nothing is the combination worth a second look.
    """
    many_dropped_many_matches = _result(dropped=WEAK_MIN_DROPPED, matches=50)
    assert assess(many_dropped_many_matches, 6).verdict == "confident"

    few_dropped_few_matches = _result(dropped=0, matches=WEAK_MAX_MATCHES)
    assert assess(few_dropped_few_matches, 3).verdict == "confident"

    both = _result(dropped=WEAK_MIN_DROPPED, matches=WEAK_MAX_MATCHES)
    assert assess(both, 6).verdict == "weak"


def test_a_verdict_explains_itself_in_words_a_person_can_read() -> None:
    """The reasons are shown, not logged. "We gave up on three of your words
    and found one dataset" is part of saying what an answer rests on."""
    assessment = assess(_result(dropped=4, matches=1), 6)
    assert assessment.reasons
    text = " ".join(assessment.reasons)
    assert "4" in text and "6" in text


# --- constraint 5: the rewrite must win on the deterministic scoreboard ----


def test_a_rewrite_that_finds_nothing_never_wins() -> None:
    assert _is_better(_result(candidates=0), _result(candidates=1)) is False


def test_finding_something_beats_finding_nothing() -> None:
    assert _is_better(_result(candidates=1), _result(candidates=0)) is True


def test_clearing_the_floor_beats_not_clearing_it() -> None:
    cleared = _result(below_floor=False, level=4)
    not_cleared = _result(below_floor=True, level=0)
    assert _is_better(cleared, not_cleared) is True
    assert _is_better(not_cleared, cleared) is False


def test_giving_up_fewer_words_wins() -> None:
    assert _is_better(_result(level=1), _result(level=3)) is True
    assert _is_better(_result(level=3), _result(level=1)) is False


def test_matching_more_datasets_is_not_winning() -> None:
    """A rewrite that matches more has usually got broader, not better.

    Broadening is the most likely accident a rewrite makes, so total_matches
    is deliberately not a tiebreaker. Equal on level and floor means the
    original stands.
    """
    assert _is_better(_result(matches=5_000), _result(matches=3)) is False


# --- constraint 3: it cannot invent vocabulary -----------------------------


def test_a_rewrite_needs_two_known_words_to_be_usable() -> None:
    """One surviving term is the coverage floor's definition of too little.

    Searching on it returns the broadest result set in the catalog, dressed
    up as a recovery.
    """
    one = Rewrite(
        terms=["rainfall"], unknown=["unobtanium"], proposed=[], reasoning="", usage=TokenUsage()
    )
    assert one.is_usable is False

    two = Rewrite(
        terms=["ambient", "air"], unknown=[], proposed=[], reasoning="", usage=TokenUsage()
    )
    assert two.is_usable is True


def test_the_term_cap_is_small_enough_to_mean_something() -> None:
    """Every term is ANDed before relaxation starts, so a long list searches
    for nothing and relaxes its way back, one query at a time."""
    assert MAX_TERMS <= 6


# --- constraint 1 and 6: when it is allowed to run at all ------------------


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {"col_enabled": True, "col_fire_on": "empty", "openai_api_key": "x"}
    base.update(overrides)
    return Settings(**base)


async def test_it_does_not_run_when_it_is_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    async def fake(*args: Any, **kwargs: Any) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr("app.orchestrator.service.rewrite_query", fake)
    attempt = await _maybe_rewrite("q", ["a"], _result(candidates=0), _settings(col_enabled=False))

    assert attempt.accepted is False
    assert not called, "a disabled feature must not reach the model"


async def test_it_does_not_run_on_a_search_that_worked(monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole point of fallback-only: a good search costs no LLM call."""
    called = False

    async def fake(*args: Any, **kwargs: Any) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr("app.orchestrator.service.rewrite_query", fake)
    assert (await _maybe_rewrite("q", ["a"], _result(), _settings())).accepted is False
    assert not called


async def test_weak_alone_does_not_fire_it_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measured on both eval sets, a weak verdict fires on 8 searches that had
    already found the right dataset. Widening is a setting, not a default."""
    called = False

    async def fake(*args: Any, **kwargs: Any) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr("app.orchestrator.service.rewrite_query", fake)
    weak = _result(dropped=WEAK_MIN_DROPPED, matches=WEAK_MAX_MATCHES)

    assert assess(weak, 6).verdict == "weak"
    assert (await _maybe_rewrite("q", ["a"] * 6, weak, _settings())).accepted is False
    assert not called

    # ... and fires when the setting says so.
    monkeypatch.setattr(
        "app.orchestrator.service.search",
        _stub_search(_result(level=0, matches=30)),
    )
    monkeypatch.setattr(
        "app.orchestrator.service.rewrite_query",
        _stub_rewrite(Rewrite(["ambient", "air"], [], [], "r", TokenUsage())),
    )
    accepted = await _maybe_rewrite("q", ["a"] * 6, weak, _settings(col_fire_on="weak"))
    assert accepted.accepted is True


def _stub_rewrite(rewrite: Rewrite) -> Any:
    async def fake(*args: Any, **kwargs: Any) -> Rewrite:
        return rewrite

    return fake


def _stub_search(result: SearchResult) -> Any:
    async def fake(*args: Any, **kwargs: Any) -> SearchResult:
        return result

    return fake


async def test_a_model_failure_leaves_the_deterministic_result_standing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed rewrite must never fail the turn.

    Deterministic retrieval already produced something; this was an attempt
    to improve it, and an attempt that errors is just an attempt that did
    not happen.
    """

    async def boom(*args: Any, **kwargs: Any) -> None:
        raise PlannerError("the model is having a day")

    monkeypatch.setattr("app.orchestrator.service.rewrite_query", boom)
    assert (await _maybe_rewrite("q", ["a"], _result(candidates=0), _settings())).accepted is False


async def test_a_declined_rewrite_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """ "These are already the right words" is a useful answer, and it saves
    the second search that a pointless rewrite would cost."""
    declined = Rewrite(
        [], [], [], "already the right words", TokenUsage(input_tokens=90), declined=True
    )
    monkeypatch.setattr("app.orchestrator.service.rewrite_query", _stub_rewrite(declined))
    attempt = await _maybe_rewrite("q", ["a"], _result(candidates=0), _settings())

    assert attempt.accepted is False
    # ... and the call it cost is still reported. A declined rewrite that
    # reports nothing makes the turn under-state what it spent.
    assert attempt.usage.input_tokens == 90


async def test_a_losing_rewrite_is_discarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model can improve retrieval by the existing scoring, or be ignored."""
    monkeypatch.setattr(
        "app.orchestrator.service.rewrite_query",
        _stub_rewrite(Rewrite(["ambient", "air"], [], [], "r", TokenUsage())),
    )
    # The retry comes back below the floor: worse than the original.
    monkeypatch.setattr("app.orchestrator.service.search", _stub_search(_result(below_floor=True)))
    assert (await _maybe_rewrite("q", ["a"], _result(level=3), _settings())).accepted is False


async def test_a_winning_rewrite_reports_what_it_substituted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both word lists travel back, because the answer is about the words
    that were USED, not the words that were asked."""
    monkeypatch.setattr(
        "app.orchestrator.service.rewrite_query",
        _stub_rewrite(
            Rewrite(["ambient", "air", "quality"], ["smog"], [], "official wording", TokenUsage())
        ),
    )
    monkeypatch.setattr(
        "app.orchestrator.service.search", _stub_search(_result(level=0, matches=40))
    )

    outcome = await _maybe_rewrite(
        "delhi pollution", ["delhi", "pollution"], _result(candidates=0), _settings()
    )

    assert outcome.accepted is True
    assert outcome.original_terms == ["delhi", "pollution"]
    assert outcome.terms == ["ambient", "air", "quality"]
    assert outcome.reasoning == "official wording"


async def test_an_unusable_rewrite_does_not_reach_a_second_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One known word is not a rewrite, and the search it would run is the
    broadest in the catalog."""
    searched = False

    async def fake_search(*args: Any, **kwargs: Any) -> SearchResult:
        nonlocal searched
        searched = True
        return _result()

    monkeypatch.setattr(
        "app.orchestrator.service.rewrite_query",
        _stub_rewrite(Rewrite(["rainfall"], ["unobtanium", "widgets"], [], "", TokenUsage())),
    )
    monkeypatch.setattr("app.orchestrator.service.search", fake_search)

    assert (await _maybe_rewrite("q", ["a"], _result(candidates=0), _settings())).accepted is False
    assert not searched
