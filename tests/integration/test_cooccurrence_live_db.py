"""Co-occurrence support, against a real Postgres index.

Support is the one retrieval signal in this system NOT derived from document
frequency, and it exists because df alone cannot tell a rare TOPIC word from a
rare FILLER word. Whether it can is a property of a real inverted index and a
real analyser, so it is tested against one - the same reason
`test_known_terms_live_db` is a live test rather than a stub.

The corpus is tests/fixtures/catalog.json. Fourteen of its records were added
for this file: the Delhi ambient-air-quality datasets that the question below
should find, and the arrest and Know-Your-Customer datasets that supply the
words `want` and `know` without sharing a single dataset with them. That is
what lets the headline failure be reproduced here instead of only on the live
162,243-row catalog.

Counts are deliberately not asserted. The fixture grows; what must hold is the
ORDERING those counts produce.
"""

import pytest

from app.db.session import session_scope
from app.orchestrator.service import search_terms
from app.search.bm25 import MIN_SUPPORT, relaxation_order
from app.search.service import _resolve_terms, _term_support, search
from app.search.types import SearchRequest

pytestmark = pytest.mark.integration

DELHI_POLLUTION = "i want to know about delhi pollution data"


async def _measure(question: str) -> tuple[dict[str, int], dict[str, int]]:
    async with session_scope() as session:
        dfs, _ = await _resolve_terms(session, search_terms(question))
        support = await _term_support(session, list(dfs))
    return dfs, support


# --- the failure this change was built for ---------------------------------


async def test_the_filler_words_are_the_rarest_words_in_the_question() -> None:
    """The premise, stated as a test so the fix cannot be read as arbitrary.
    `want` and `know` are rarer than `pollution` and `delhi`, so document
    frequency ranks them the two MOST informative terms in the question."""
    dfs, _ = await _measure(DELHI_POLLUTION)

    assert dfs["want"] < dfs["pollut"]
    assert dfs["know"] < dfs["delhi"]


async def test_df_alone_gives_up_the_topic_and_keeps_the_filler() -> None:
    """The bug. Relaxation drops from the END of this list."""
    dfs, _ = await _measure(DELHI_POLLUTION)
    order = relaxation_order(dfs)

    assert order[-2:] == ["delhi", "pollut"], "the topic words were dropped first"


async def test_the_filler_words_share_no_dataset_with_the_topic() -> None:
    """What support measures, and why it can tell the two groups apart."""
    _, support = await _measure(DELHI_POLLUTION)

    assert support["want"] < MIN_SUPPORT
    assert support["know"] < MIN_SUPPORT
    assert support["pollut"] >= MIN_SUPPORT
    assert support["delhi"] >= MIN_SUPPORT


async def test_support_gives_up_the_filler_and_keeps_the_topic() -> None:
    """The fix, as the inverse of test_df_alone_gives_up_the_topic..."""
    dfs, support = await _measure(DELHI_POLLUTION)
    order = relaxation_order(dfs, support)

    assert order[:2] == ["delhi", "pollut"]
    assert set(order[-2:]) == {"know", "want"}


async def test_the_question_reaches_delhi_air_quality_end_to_end() -> None:
    """Through the real search, not just the ordering function. Before this
    change the same question returned the Know India Programme."""
    result = await search(SearchRequest(topic_terms=search_terms(DELHI_POLLUTION), limit=10))

    assert result.candidates, "the search must not come back empty"
    assert not result.below_floor, "two topic terms matched, so the floor is cleared"
    assert set(result.terms_used) == {"pollution", "delhi"}
    assert set(result.terms_dropped) == {"want", "know"}
    titles = " ".join(c.title for c in result.candidates).lower()
    assert "delhi" in titles


# --- the risks the change carries ------------------------------------------


async def test_a_word_in_a_single_dataset_is_not_treated_as_filler() -> None:
    """A word appearing in ONE dataset cannot co-occur with anything twice, so
    judging it against MIN_SUPPORT flatly would condemn the most informative
    words in the catalog. The threshold is min(MIN_SUPPORT, df)."""
    async with session_scope() as session:
        dfs, _ = await _resolve_terms(session, ["rainfall", "surat"])
        support = await _term_support(session, list(dfs))

    rare = min(dfs, key=lambda t: dfs[t])
    assert dfs[rare] == 1, f"the premise: {rare!r} is in exactly one dataset"
    assert support[rare] >= min(MIN_SUPPORT, dfs[rare])
    assert relaxation_order(dfs, support)[0] == rare, "it must be given up LAST"


async def test_support_never_reorders_a_question_the_fixture_covers() -> None:
    """The regression net. Every eval question was written from a dataset in
    the catalog, so none contains a disconnected rare word - the change must
    be invisible to all of them.

    Only the questions whose subject this fixture actually holds are listed.
    Run against the live 162,243-record catalog the property holds for all
    forty, and that measurement is recorded in the README; run against 140
    records it holds for thirty-two, because in a corpus that small genuine
    topic words have nothing to co-occur WITH. See
    test_a_thin_corpus_makes_support_fire_on_real_topic_words, which pins
    that limitation rather than letting this test hide it.
    """
    questions = [
        "What was the total annual rainfall by subdivision in 1950?",
        "rainfall by subdivision 1950",
        "What is the average modal price across mandis in Maharashtra?",
        "mandi prices maharashtra",
    ]
    for question in questions:
        dfs, support = await _measure(question)
        with_support = relaxation_order(dfs, support)
        df_only = relaxation_order(dfs)
        assert with_support == df_only, f"support changed the order for: {question}"


async def test_a_thin_corpus_makes_support_fire_on_real_topic_words() -> None:
    """The limitation, pinned so it is impossible to forget.

    Support asks whether a word shares a dataset with another word of the
    question, so its answer depends on how DENSE the corpus is. `community`
    and `centres` are both real topic words, and across 162,243 datasets they
    co-occur hundreds of times; across these 140 they do not clear the
    threshold, so the rule demotes them.

    This is why support is a RELAXATION ORDER and not a filter: a demoted term
    is still required at level 0 and only given up when the search would
    otherwise return nothing. The cost of being wrong is an ordering, not an
    exclusion - which is the property that makes the rule safe to ship against
    a corpus whose density nobody controls.
    """
    question = "How many community health centres were functioning in government buildings in 2016?"
    dfs, support = await _measure(question)

    assert support["communiti"] < MIN_SUPPORT, "the premise: thin corpus, no co-occurrence"
    assert relaxation_order(dfs, support) != relaxation_order(dfs)
    assert set(relaxation_order(dfs, support)) == set(dfs), "demoted, never discarded"


# --- the probe itself ------------------------------------------------------


async def test_a_word_absent_from_the_catalog_has_no_support() -> None:
    async with session_scope() as session:
        dfs, _ = await _resolve_terms(session, ["zzzqqxunobtanium", "rainfall"])
        support = await _term_support(session, list(dfs))

    assert support.get("zzzqqxunobtanium", 0) == 0


async def test_support_stops_counting_at_the_threshold() -> None:
    """The probe counts to MIN_SUPPORT and no further, because no caller reads
    a larger value. That cap is what keeps it affordable on a common pair."""
    async with session_scope() as session:
        support = await _term_support(session, ["rainfal", "district", "state"])

    assert max(support.values()) == MIN_SUPPORT


async def test_a_single_term_has_no_pair_to_measure() -> None:
    async with session_scope() as session:
        assert await _term_support(session, ["rainfal"]) == {"rainfal": 0}
        assert await _term_support(session, []) == {}


async def test_support_is_symmetric() -> None:
    """Each pair is probed once and credited to both terms, so the order the
    lexemes arrive in cannot change the answer."""
    async with session_scope() as session:
        forward = await _term_support(session, ["delhi", "pollut", "want"])
        backward = await _term_support(session, ["want", "pollut", "delhi"])

    assert forward == backward
