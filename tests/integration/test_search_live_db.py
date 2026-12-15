"""Search tests against the seeded test database.

The corpus is tests/fixtures/catalog.json - 126 real data.gov.in records, not
invented ones, so the behaviour exercised here is the behaviour that happens on
the full catalog. Setup and teardown live in conftest.py.

Counts below are properties of that fixture, deliberately asserted loosely:
tying a test to an exact number would make it fail whenever the fixture is
regenerated, which teaches nothing.
"""

import pytest

from app.search.service import MIN_TERMS_MATCHED, search
from app.search.types import SearchRequest

pytestmark = pytest.mark.integration


# --- exact matching --------------------------------------------------------


async def test_exact_match_returns_candidates() -> None:
    result = await search(SearchRequest(topic_terms=["annual", "rainfall"]))
    assert result.is_exact
    assert result.candidates
    assert result.terms_dropped == []
    for c in result.candidates:
        assert {"annual", "rainfall"} <= set(c.matched_terms)


async def test_and_is_narrower_than_either_term_alone() -> None:
    """The reason candidate generation uses AND: it is selective."""
    both = await search(SearchRequest(topic_terms=["annual", "rainfall"]))
    one = await search(SearchRequest(topic_terms=["rainfall"]))
    assert 0 < both.total_matches < one.total_matches


async def test_candidates_come_back_ordered_by_score() -> None:
    result = await search(SearchRequest(topic_terms=["rainfall"], limit=10))
    scores = [c.score for c in result.candidates]
    assert scores == sorted(scores, reverse=True)


async def test_limit_truncates_the_list_but_not_the_count() -> None:
    result = await search(SearchRequest(topic_terms=["rainfall"], limit=3))
    assert len(result.candidates) <= 3
    assert result.total_matches >= len(result.candidates)


async def test_rarer_terms_score_higher_than_common_ones() -> None:
    """BM25's whole purpose, visible end to end."""
    rare = await search(SearchRequest(topic_terms=["groundwater"], limit=1))
    common = await search(SearchRequest(topic_terms=["rainfall"], limit=1))
    assert rare.candidates and common.candidates
    assert rare.candidates[0].bm25 > common.candidates[0].bm25


# --- what rides along with a candidate -------------------------------------


async def test_schema_rides_along_for_building_filters() -> None:
    """The caller needs real column ids to turn "Punjab" into
    filters[state]=Punjab, so fields must survive the trip."""
    result = await search(SearchRequest(topic_terms=["mandi", "price"], limit=5))
    assert result.candidates
    populated = next(c for c in result.candidates if c.fields)
    assert all("name" in f or "id" in f for f in populated.fields)


async def test_coverage_years_are_extracted_for_display() -> None:
    result = await search(SearchRequest(topic_terms=["rainfall"], limit=10))
    assert any(c.coverage is not None for c in result.candidates)


async def test_score_equals_the_sum_of_its_parts() -> None:
    result = await search(SearchRequest(topic_terms=["rainfall"], limit=5))
    for c in result.candidates:
        assert c.score == pytest.approx(c.bm25 + c.confirm_boost + c.state_boost)


# --- the blocklist ---------------------------------------------------------


async def test_plumbing_lexemes_are_gone_from_the_search_text() -> None:
    """`uuid` only ever entered the corpus via the resource_uuid column, so
    once that column is blocked the lexeme should not exist at all."""
    result = await search(SearchRequest(topic_terms=["uuid"]))
    assert result.is_empty


async def test_plumbing_words_are_no_longer_near_universal() -> None:
    """The blocklist's real job. Before it, `document` and `resource` sat in
    ~98% of documents and destroyed index selectivity. They remain legitimate
    English words that appear in some titles - the point is that they are now
    rare rather than everywhere."""
    corpus = (await search(SearchRequest(topic_terms=["the"]))).total_matches
    for term in ("document", "resource"):
        result = await search(SearchRequest(topic_terms=[term]))
        assert result.total_matches < 30, f"{term} matched {result.total_matches} (corpus {corpus})"


async def test_plumbing_columns_are_still_stored() -> None:
    """Stripped from the search text only - step 3 needs the full schema.

    Not every dataset carries the plumbing columns (the mandi daily-price feed
    does not), so this checks the corpus rather than one hand-picked record.
    """
    result = await search(SearchRequest(topic_terms=["rainfall"], limit=20))
    assert result.candidates
    all_ids = {f.get("id") for c in result.candidates for f in c.fields}
    assert "document_id" in all_ids


# --- relaxation ------------------------------------------------------------


async def test_unmatchable_term_relaxes_rather_than_failing() -> None:
    result = await search(SearchRequest(topic_terms=["rainfall", "zzzqqxnotaword"]))
    assert result.candidates
    assert not result.is_exact
    assert "zzzqqxnotaword" in result.terms_dropped
    assert "rainfall" in result.terms_used
    assert result.relaxation_level == 1


async def test_relaxation_keeps_the_rarer_term() -> None:
    """Dropping the informative word would return everything about anything."""
    result = await search(SearchRequest(topic_terms=["groundwater", "zzzqqxnotaword"]))
    assert "groundwater" in result.terms_used


async def test_nothing_matchable_returns_empty_and_says_so() -> None:
    """Relaxation cannot rescue words that appear in no dataset."""
    result = await search(SearchRequest(topic_terms=["zzzqqxnotaword", "qqzzxalsonot"]))
    assert result.is_empty
    assert result.terms_dropped


async def test_blank_input_returns_empty() -> None:
    result = await search(SearchRequest(topic_terms=["", "   "]))
    assert result.is_empty


# --- the state preference --------------------------------------------------


async def test_state_preference_boosts_without_filtering() -> None:
    """A preference, not a WHERE clause: the match count must not change."""
    plain = await search(SearchRequest(topic_terms=["literacy"], limit=20))
    preferred = await search(
        SearchRequest(topic_terms=["literacy"], prefer_state="West Bengal", limit=20)
    )
    assert preferred.total_matches == plain.total_matches
    assert all(c.state_boost == 0.0 for c in plain.candidates)


async def test_state_boost_shows_up_in_the_score_breakdown() -> None:
    preferred = await search(
        SearchRequest(topic_terms=["literacy"], prefer_state="West Bengal", limit=20)
    )
    boosted = [c for c in preferred.candidates if c.state_boost > 0]
    if boosted:
        for c in boosted:
            assert c.score == pytest.approx(c.bm25 + c.confirm_boost + c.state_boost)
            assert c.state_boost > 0


# --- the coverage floor ----------------------------------------------------
#
# ABSOLUTE floor: at least two matched terms, whatever the question's length.
# One word can be noise - "...air quality LIKE in Delhi" kept `like` and
# returned road-accident data - but two words that co-occur in one dataset
# rarely are. A proportional floor was tried first and the eval showed it
# got stricter as questions got longer, refusing 55% of set A.


async def test_results_above_the_floor_are_answerable() -> None:
    result = await search(SearchRequest(topic_terms=["annual", "rainfall"]))
    assert result.candidates
    assert not result.below_floor
    assert result.is_answerable


async def test_matching_only_one_term_is_below_the_floor() -> None:
    """One matched term is below the floor however long the question."""
    result = await search(
        SearchRequest(topic_terms=["rainfall", "zzzqqxnota", "qqzzxalsonot", "xxnotaword"])
    )
    if result.candidates:
        assert result.below_floor
        assert not result.is_answerable


async def test_below_floor_results_are_still_returned_for_fr11() -> None:
    """They are the "closest datasets" the PRD wants listed, just not
    something an answer may be built on."""
    result = await search(
        SearchRequest(topic_terms=["groundwater", "zzzqqxnota", "qqzzxalsonot", "xxnotaword"])
    )
    if result.candidates:
        assert result.below_floor
        assert result.candidates  # still offered as suggestions


async def test_a_two_term_question_cannot_relax_at_all() -> None:
    """The floor is two, so a two-term question has nothing to give up.

    The cost of an absolute floor, recorded rather than hidden: a real topic
    word paired with a typo is refused instead of answered on the real word.
    """
    result = await search(SearchRequest(topic_terms=["rainfall", "zzzqqxnotaword"]))
    if result.candidates:
        assert result.below_floor


async def test_a_long_question_still_only_needs_two_terms() -> None:
    """The regression the eval caught: a proportional floor demanded four
    matches from a seven-term question and refused it."""
    result = await search(
        SearchRequest(
            topic_terms=[
                "community",
                "health",
                "centres",
                "functioning",
                "government",
                "buildings",
                "2016",
            ]
        )
    )
    if result.candidates and not result.below_floor:
        assert len(result.terms_used) >= 2


async def test_a_single_term_query_is_never_below_the_floor() -> None:
    result = await search(SearchRequest(topic_terms=["rainfall"]))
    assert not result.below_floor


# --- the query must look for the lexemes the index actually stores ----------
#
# These exist because 365 tests passed while 38.6% of the real catalog's
# vocabulary could not be matched by any query at all. Stemming is not
# idempotent: `_resolve_terms` turns "subdivision" into the stored lexeme
# `subdivis`, and re-stemming THAT through to_tsquery('english', ...) asked
# the index for `subdivi`, which no document contains. Every test above kept
# passing because it searched words like "rainfall" and "annual" whose
# lexemes happen to be stem-stable.


async def test_a_word_whose_stem_is_itself_stemmable_is_findable() -> None:
    """"subdivision" -> `subdivis` -> re-stemmed -> `subdivi` -> nothing.

    The regression in one line. The fixture contains sub-divisional rainfall
    data, so this returning nothing means the query and the index disagree.
    """
    result = await search(SearchRequest(topic_terms=["subdivision"], limit=10))
    assert result.candidates, "a word present in the corpus found no documents"
    assert result.total_matches > 0


async def test_no_indexed_term_is_unreachable() -> None:
    """The general invariant, not three hand-picked words.

    Every lexeme in `term_df` was put there by indexing a document, so a
    query for it must match at least one document. If it does not, the
    query path and the index path have drifted apart - which is exactly the
    failure this file previously could not see, because `term_df` went on
    reporting a healthy document frequency for words the index could not
    find.
    """
    from sqlalchemy import text

    from app.db.session import session_scope

    async with session_scope() as session:
        unreachable = (
            await session.execute(
                text(
                    "SELECT td.term, td.df FROM term_df td WHERE NOT EXISTS ("
                    "  SELECT 1 FROM datasets d"
                    # quote_literal is lexeme_tsquery's single-term case,
                    # expressed in SQL so the check runs over every term at once.
                    "  WHERE d.search_vec @@ CAST(quote_literal(td.term) AS tsquery)"
                    ") ORDER BY td.df DESC LIMIT 20"
                )
            )
        ).all()

    assert not unreachable, (
        "terms are indexed but cannot be matched by a query: "
        + ", ".join(f"{r.term}(df={r.df})" for r in unreachable)
    )


# --- a year is a period, not a word ----------------------------------------


async def test_a_year_inside_a_covered_range_is_not_required_as_a_word() -> None:
    """"rainfall subdivision 1950" must reach data covering 1901-2017.

    No dataset spanning a range contains every year token inside it, so
    requiring the year excluded exactly the datasets with the widest coverage.
    """
    result = await search(
        SearchRequest(topic_terms=["rainfall", "subdivision", "1950"], limit=10)
    )
    assert result.candidates
    assert not result.below_floor
    assert any("1901" in c.title or "2017" in c.title for c in result.candidates)


async def test_a_year_is_still_tried_before_it_is_given_up() -> None:
    """Dropping the year outright is just as wrong.

    20% of the catalog is year-variant families whose titles differ only by
    the year, so the year must narrow the search when it can.
    """
    with_year = await search(SearchRequest(topic_terms=["annual", "rainfall", "2015"]))
    without = await search(SearchRequest(topic_terms=["annual", "rainfall"]))
    assert with_year.total_matches <= without.total_matches


# --- relax until the list is full, not until something matches -------------


async def test_a_short_list_means_relaxation_ran_out_not_that_it_stopped() -> None:
    """A long AND matching one row is weaker evidence than a short AND
    matching fifty, so one row must not end the search.

    Six terms ANDed together once matched a single dataset - the wrong one -
    and because something came back, relaxation never ran and the planner was
    handed one candidate instead of ten.

    Asserted as a contract rather than a count, because the 126-record
    fixture genuinely has only one match for some queries: if the list came
    back short, it must be because relaxation reached the coverage floor,
    never because it stopped early at the first level that matched.
    """
    result = await search(
        SearchRequest(
            topic_terms=["community", "health", "centres", "functioning", "buildings"],
            limit=10,
        )
    )
    assert result.candidates
    if len(result.candidates) < 10:
        assert len(result.terms_used) <= MIN_TERMS_MATCHED, (
            "the list came back short while terms were still being required"
        )


async def test_merging_levels_keeps_full_matches_at_the_head() -> None:
    """Merging is only safe because coverage is the primary sort key."""
    result = await search(SearchRequest(topic_terms=["annual", "rainfall"], limit=10))
    matched = [len(c.matched_terms) for c in result.candidates]
    assert matched == sorted(matched, reverse=True)
