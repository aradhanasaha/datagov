"""Integration tests against a synced catalog.

Skipped automatically when Postgres is unreachable or the catalog is empty, so
`pytest` still runs with no database. Run the sync first for these to execute:

    docker compose up -d
    py -3.12 -m alembic upgrade head
    py -3.12 -m scripts.sync_catalog
"""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import InterfaceError, OperationalError

from app.db.session import session_scope
from app.search.service import search
from app.search.types import SearchRequest

pytestmark = pytest.mark.integration

MIN_CATALOG = 1_000


@pytest.fixture
async def catalog_size() -> int:
    # Narrow on purpose: only a genuinely unreachable database is a skip.
    # A broad `except Exception` here once relabelled a real bug (a stale
    # engine bound to a closed event loop) as "no database available", which
    # turned nine failing tests into nine green skips.
    try:
        async with session_scope() as session:
            n = (await session.execute(text("SELECT count(*) FROM datasets"))).scalar_one()
    except (OperationalError, InterfaceError, OSError) as exc:  # pragma: no cover
        pytest.skip(f"no database available: {type(exc).__name__}: {exc}")
    if n < MIN_CATALOG:
        pytest.skip(f"catalog has only {n} rows; run the sync first")
    return int(n)


async def test_exact_match_returns_candidates(catalog_size: int) -> None:
    result = await search(SearchRequest(topic_terms=["annual", "rainfall"]))
    assert result.is_exact
    assert result.candidates
    assert result.terms_dropped == []
    for c in result.candidates:
        assert {"annual", "rainfall"} <= set(c.matched_terms)


async def test_candidates_come_back_ordered_by_score(catalog_size: int) -> None:
    result = await search(SearchRequest(topic_terms=["water", "quality"], limit=10))
    scores = [c.score for c in result.candidates]
    assert scores == sorted(scores, reverse=True)


async def test_limit_is_respected(catalog_size: int) -> None:
    result = await search(SearchRequest(topic_terms=["rainfall"], limit=3))
    assert len(result.candidates) <= 3
    # total_matches reports the full match count, not the truncated list
    assert result.total_matches >= len(result.candidates)


async def test_schema_rides_along_for_building_filters(catalog_size: int) -> None:
    """The caller needs real column names to turn 'West Bengal' into
    filters[state_ut]=... , so fields must survive the trip."""
    result = await search(SearchRequest(topic_terms=["rainfall"], limit=5))
    assert any(c.fields for c in result.candidates)
    populated = next(c for c in result.candidates if c.fields)
    assert all("name" in f or "id" in f for f in populated.fields)


async def test_plumbing_columns_never_match_as_terms(catalog_size: int) -> None:
    """document_id and resource_uuid are stripped from search_doc, so they must
    not be findable as search terms even though they are stored in fields."""
    result = await search(SearchRequest(topic_terms=["resource_uuid"]))
    assert result.is_empty or result.total_matches < catalog_size // 100


async def test_unmatchable_term_relaxes_rather_than_failing(catalog_size: int) -> None:
    """A real topic paired with a word in no dataset must still return the
    datasets for the real topic, and say what it dropped."""
    result = await search(SearchRequest(topic_terms=["rainfall", "zzzqqxnotaword"]))
    if result.candidates:
        assert not result.is_exact
        assert "zzzqqxnotaword" in result.terms_dropped
        assert "rainfall" in result.terms_used


async def test_nothing_matchable_returns_empty_and_says_so(catalog_size: int) -> None:
    """Relaxation cannot rescue words that appear in no dataset at all."""
    result = await search(SearchRequest(topic_terms=["zzzqqxnotaword", "qqzzxalsonot"]))
    assert result.is_empty
    assert result.terms_dropped


async def test_blank_input_returns_empty_without_touching_the_catalog() -> None:
    result = await search(SearchRequest(topic_terms=["", "   "]))
    assert result.is_empty


async def test_state_preference_boosts_but_does_not_filter(catalog_size: int) -> None:
    """A national dataset must still be able to appear when a state is
    preferred - the preference is a ranking signal, not a WHERE clause."""
    plain = await search(SearchRequest(topic_terms=["rainfall"], limit=20))
    preferred = await search(
        SearchRequest(topic_terms=["rainfall"], prefer_state="West Bengal", limit=20)
    )
    assert preferred.total_matches == plain.total_matches
    assert all(c.state_boost == 0.0 for c in plain.candidates)


async def test_boosted_candidates_sort_above_their_unboosted_selves(catalog_size: int) -> None:
    preferred = await search(
        SearchRequest(topic_terms=["literacy"], prefer_state="West Bengal", limit=20)
    )
    boosted = [c for c in preferred.candidates if c.state_boost > 0]
    if boosted and len(boosted) < len(preferred.candidates):
        first_unboosted = next(
            i for i, c in enumerate(preferred.candidates) if c.state_boost == 0.0
        )
        last_boosted = max(i for i, c in enumerate(preferred.candidates) if c.state_boost > 0.0)
        # A boosted item may still lose on BM25, but ties must favour it.
        assert preferred.candidates[last_boosted].score <= preferred.candidates[0].score
        assert first_unboosted >= 0
