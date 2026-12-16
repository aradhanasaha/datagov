"""The gate the COL's vocabulary passes through, against the real index.

This is constraint 3, and it is the one that decides whether the model is
assisting retrieval or replacing it. A rewrite may only use words the corpus
demonstrably contains, so the model can map `chcs` onto `community health
centres` but cannot invent a word and have retrieval quietly search for
nothing.

Checked against the live index rather than a stub, because the whole point is
agreement with what `to_tsvector` actually stored - and that agreement has
already broken twice in this project, both times silently.
"""

import pytest
from sqlalchemy import text

from app.db.session import session_scope
from app.search.service import resolve_known_terms

pytestmark = pytest.mark.integration


async def test_a_word_the_catalog_has_never_seen_is_rejected() -> None:
    async with session_scope() as session:
        known, unknown = await resolve_known_terms(session, ["rainfall", "zzzqqxunobtanium"])

    assert "rainfall" in known
    assert "zzzqqxunobtanium" in unknown


async def test_the_caller_gets_their_own_spelling_back() -> None:
    """These words are shown to a person. Telling them `centr` was unknown
    would be both true and useless."""
    async with session_scope() as session:
        known, _ = await resolve_known_terms(session, ["Centres"])

    assert known == ["Centres"], "the stem must not leak out of the gate"


async def test_a_multi_word_term_counts_as_known_when_any_part_is_indexed() -> None:
    """The model returns phrases as single strings: "air quality" is one term
    that produces two lexemes. Rejecting it because it is not one lexeme would
    throw away the rewrites most likely to be right."""
    async with session_scope() as session:
        known, unknown = await resolve_known_terms(session, ["air quality"])

    assert known == ["air quality"]
    assert not unknown


async def test_nothing_in_means_nothing_out() -> None:
    async with session_scope() as session:
        assert await resolve_known_terms(session, []) == ([], [])
        assert await resolve_known_terms(session, ["", "   "]) == ([], [])


async def test_every_word_it_accepts_is_one_a_query_can_actually_match() -> None:
    """The gate and the search must agree about what exists.

    A word accepted here but unmatchable by a query would send the COL's
    rewrite to a search that returns nothing - exactly the silent failure
    that double stemming caused across 38.6% of indexed terms.
    """
    words = ["rainfall", "subdivision", "Centres", "air quality", "SO2"]
    async with session_scope() as session:
        known, _ = await resolve_known_terms(session, words)

        for word in known:
            matched = (
                await session.execute(
                    text(
                        "SELECT count(*) FROM datasets d "
                        "WHERE d.search_vec @@ plainto_tsquery('english', :w)"
                    ),
                    {"w": word},
                )
            ).scalar_one()
            assert matched > 0, f"{word!r} passed the gate but matches no document"
