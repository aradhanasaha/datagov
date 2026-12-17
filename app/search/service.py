"""Dataset discovery: two-stage retrieval over the local catalog.

Stage A  candidate generation, in Postgres: AND the query's terms against the
         GIN-indexed tsvector. AND rather than OR, because OR on a common term
         matches half the catalog and forces a sequential scan - measured at
         162k rows, 'rainfall | district' took 1,304 ms over 81,292 rows while
         'rainfall & district' took 9.6 ms over 15.

Stage B  scoring, in Python: BM25 over the handful of candidates, using global
         document frequencies from `term_df`. BM25's IDF is corpus-wide, so it
         cannot be derived from the candidate set - that is what `term_df` is
         for.

When nothing matches, terms are dropped one at a time, least informative
first, and the result records what was dropped so the caller can tell the user.
"Least informative" is judged by two signals, not one: document frequency, and
co-occurrence support - how many datasets a term shares with another term of
the same query. df alone protects a rare word that has nothing to do with the
question, which is how "i want to know about delhi pollution data" came to
search for `want & know`. See `relaxation_order` and `_term_support`.
"""

import json
import logging
import re
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.types import Text

from app.db.models import TEXT_SEARCH_CONFIG
from app.db.session import session_scope
from app.search.bm25 import (
    MIN_SUPPORT,
    bm25_score,
    confirm_boost,
    relaxation_order,
    state_boost,
)
from app.search.types import Candidate, SearchRequest, SearchResult
from app.search.years import YearRange, extract_years

logger = logging.getLogger(__name__)

# Upper bound on rows pulled back for scoring. AND keeps candidate sets small
# (measured 1-791 for ordinary topics), but a heavily relaxed query can match
# thousands, and scoring those in Python would be wasted work.
CANDIDATE_CAP = 500

# The coverage floor, as an ABSOLUTE count rather than a fraction.
#
# Relaxing all the way to ONE term let a rare English verb win: "...air
# quality LIKE in Delhi" kept `like` and retrieved road-accident data, because
# `like` was rarer than air, quality or delhi. So a floor is needed.
#
# It was first written as 50% of terms, and the eval showed why that is wrong:
# `search_terms` leaves 5.8 terms per question on average, so a 7-term
# question demanded 4 matches when only 3 were topical, and 55% of set A was
# refused before any LLM call. A proportional floor gets STRICTER as questions
# get longer, which is backwards - longer questions carry more filler, not
# less.
#
# Two matched terms is the invariant that matters: one word can be noise,
# two words that co-occur in the same dataset rarely are.
MIN_TERMS_MATCHED = 2

# Each input term is resolved SEPARATELY, so every lexeme keeps a link back
# to the word the user actually typed. With stemming on, the lexeme is not
# the word - "rainfall" becomes "rainfal" - and reporting stems to a reader
# looks like a bug: "Showing matches for: rainfal | subdivis".
_LEXEMES_SQL = text(
    "SELECT t.term AS raw, l.lexeme, COALESCE(td.df, 0) AS df "
    "FROM unnest(CAST(:terms AS text[])) AS t(term) "
    f"CROSS JOIN LATERAL unnest(to_tsvector('{TEXT_SEARCH_CONFIG}', t.term)) AS l "
    "LEFT JOIN term_df td ON td.term = l.lexeme"
)

_STATS_SQL = text("SELECT n_docs, avgdl FROM corpus_stats WHERE id = 1")

# Co-occurrence support: for each PAIR of query lexemes, how many datasets
# contain both. One round trip for every pair, and the inner LIMIT is what
# makes it affordable.
#
# LIMIT :cap, not a true count. The ordering rule only asks whether a term
# co-occurs with another AT ALL (MIN_SUPPORT is 2), so counting past the
# threshold is work whose answer is never read. Postgres stops the scan there.
# Measured over the 40-question eval set: median 6 ms, worst 85 ms on a
# nine-term question, against a 5.5 s p95 for the whole turn.
#
# The tsquery strings are built in Python by lexeme_tsquery and passed as a
# parameter array, so no lexeme is ever concatenated into SQL text.
_SUPPORT_SQL = text(
    "SELECT p.i AS i, p.j AS j, "
    "  (SELECT count(*) FROM ("
    "     SELECT 1 FROM datasets d "
    "      WHERE d.search_vec @@ CAST(p.qry AS tsquery) "
    "      LIMIT :cap) s) AS n "
    "FROM unnest("
    "  CAST(:qrys AS text[]), CAST(:lefts AS int[]), CAST(:rights AS int[])"
    ") AS p(qry, i, j)"
)

_CANDIDATES_SQL = (
    "SELECT d.resource_id, d.title, d.org, d.sector, "
    "       d.fields::text AS fields_json, "
    "       d.doc_len, d.confirm_count, "
    "       (SELECT jsonb_object_agg(u.lexeme, array_length(u.positions, 1)) "
    "          FROM unnest(d.search_vec) u "
    "         WHERE u.lexeme = ANY(:lexemes))::text AS tfs_json, "
    "       {state_expr} AS mentions_state, "
    "       count(*) OVER () AS total_matches "
    "FROM datasets d "
    "WHERE d.search_vec @@ CAST(:tsquery AS tsquery) "
    # Filter on :tsquery (AND, possibly relaxed) but order by :rank_tsquery
    # (OR over EVERY term the user gave). The cap below truncates, so it has
    # to truncate by the same notion of relevance Python will score with --
    # ordering by the relaxed query would cut datasets that contain a dropped
    # term, which are exactly the ones scoring is about to promote.
    "ORDER BY ts_rank(d.search_vec, CAST(:rank_tsquery AS tsquery)) DESC "
    "LIMIT :cap"
)


# A year in the question is a PERIOD, not a word.
#
# "rainfall by subdivision 1950" was unanswerable because `1950` was ANDed
# against the catalog text, and "Sub Divisional Monthly Rainfall from 1901 to
# 2017" does not contain the token 1950 - it states a RANGE. No dataset
# covering a span can contain every year token inside it, so requiring the
# year excludes exactly the datasets with the broadest coverage.
#
# Dropping the year from the AND is not enough on its own, because 20% of the
# catalog is year-variant families whose titles differ ONLY by the year
# ("Ambient Air Quality ... 2007 / 2008 / 2009"), where the year is the only
# thing that tells them apart. So the year moves from the filter to the sort,
# where `extract_years` already reads the period off each title:
#
#     covers the year            -> ranks first   (both cases above)
#     says nothing about a year  -> ranks next    (silence is not evidence)
#     covers a different period   -> ranks last    (explicit mismatch)
#
# The year still contributes to BM25 when a title does contain it, so the
# year-variant families keep their natural advantage.
_YEAR = re.compile(r"^(?:19|20)\d{2}$")


def _years_last(lexemes: list[str]) -> tuple[list[str], list[int]]:
    """Move year lexemes to the end of the relaxation order.

    Relaxation drops from the END of this list, so a year is the FIRST thing
    given up - but it is still tried. Both halves of that matter:

      TRIED, because 20% of the catalog is year-variant families whose titles
      differ only by the year ("Ambient Air Quality ... 2007 / 2008 / 2009").
      There the year is the only discriminator, and requiring it is what makes
      "so2 chhattisgarh 2013" land on the 2013 edition. Dropping it outright
      widened "crimes against scheduled castes 2019" from a handful of
      candidates to 188 and lost the right one.

      GIVEN UP FIRST, because a dataset covering a SPAN states the span, not
      every year in it, so requiring the year excludes precisely the datasets
      with the broadest coverage. "Sub Divisional Monthly Rainfall from 1901
      to 2017" does not contain the token 1950.

    Ordering by document frequency cannot express this: 1950 (df=56) looks
    rarer, and therefore more informative, than `rainfall` (df=70), so the
    topic word was dropped and the year kept. A year is never the topic.
    """
    topics = [lex for lex in lexemes if not _YEAR.match(lex)]
    year_lexemes = [lex for lex in lexemes if _YEAR.match(lex)]
    years = sorted({int(lex) for lex in year_lexemes})
    # A question that is ONLY a year has no topic to fall back on.
    if not topics:
        return lexemes, years
    return topics + year_lexemes, years


def _period_tier(coverage: YearRange | None, years: list[int]) -> int:
    """2 covers every asked year, 1 says nothing, 0 contradicts."""
    if not years:
        return 1
    if coverage is None:
        return 1
    return 2 if all(coverage.covers(y) for y in years) else 0


def lexeme_tsquery(lexemes: list[str], operator: str = "&") -> str:
    """Build a tsquery from lexemes ALREADY RESOLVED against the index.

    These lexemes came out of `to_tsvector(TEXT_SEARCH_CONFIG, ...)`, so they
    are the exact tokens stored in `search_vec`. They must go back verbatim.
    Handing them to `to_tsquery(config, ...)` re-analyses them, and that broke
    retrieval twice over:

      STEMMING IS NOT IDEMPOTENT. "subdivision" indexes as `subdivis`;
      re-stemming that asks the index for `subdivi`, which no document holds.
      38.6% of the catalog's 48,283 indexed terms - overwhelmingly those whose
      stem still ends in -s - could not be matched by any query at all.

      A HYPHENATED LEXEME BECOMES A PHRASE QUERY. `crop-wis` re-parses to
      `'crop-wis' <-> 'crop' <-> 'wis'`, demanding three tokens at consecutive
      positions, while the document actually holds `'crop-wis':1 'crop':2
      'wise':3`. The adjacency fails on the third token and the match is lost.

    Both were silent because `term_df` is built from the documents and went on
    reporting a healthy document frequency for words the index could not find,
    so IDF said the word was common while the query returned nothing.

    Casting a quoted literal performs no stemming, no parsing and no phrase
    construction - the lexeme is matched as itself. `operator` is "&" for the
    candidate filter and "|" for the ranking expression.
    """
    quoted = ["'" + lex.replace("'", "''") + "'" for lex in lexemes if lex]
    return f" {operator} ".join(quoted)


def _decode_json(value: Any, fallback: Any) -> Any:
    """asyncpg hands jsonb back as text for raw SQL; decode defensively."""
    if value is None:
        return fallback
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return fallback
    return value


async def _resolve_terms(
    session: AsyncSession, topic_terms: list[str]
) -> tuple[dict[str, int], dict[str, str]]:
    """Resolve the caller's words to lexemes, their df, and back again.

    Normalisation is done BY POSTGRES rather than in Python, so the tokens
    used for scoring are exactly the tokens stored in `search_vec`. A Python
    tokeniser would drift from to_tsvector(TEXT_SEARCH_CONFIG, ...) over
    hyphens, numbers and punctuation, and the mismatch would be silent.

    Returns (df by lexeme, original spelling by lexeme). The second map exists
    so the user is told which of THEIR words were used or dropped, rather than
    the stems those words produced.
    """
    terms = [t.strip() for t in topic_terms if t and t.strip()]
    if not terms:
        return {}, {}
    rows = (await session.execute(_LEXEMES_SQL, {"terms": terms})).all()
    dfs: dict[str, int] = {}
    spelling: dict[str, str] = {}
    for row in rows:
        dfs[row.lexeme] = int(row.df)
        # First word wins when two words stem alike, so the reader always
        # sees something they actually typed.
        spelling.setdefault(row.lexeme, row.raw)
    return dfs, spelling


async def resolve_known_terms(
    session: AsyncSession, words: list[str]
) -> tuple[list[str], list[str]]:
    """Split proposed words into those the catalog indexes and those it does not.

    THE GATE THE COL PASSES THROUGH. A rewrite may only use vocabulary the
    corpus demonstrably contains, so the model cannot invent a word and have
    retrieval quietly search for nothing. Resolution runs through the same
    to_tsvector the documents were indexed with, then checks `term_df`, so
    "Centres" and "centre" both land on the lexeme the index actually holds.

    Returns (known words, unknown words) in the caller's own spelling, because
    these are shown to a person: telling them `centr` was unknown would be
    both true and useless.
    """
    cleaned = [w.strip() for w in words if w and w.strip()]
    if not cleaned:
        return [], []

    rows = (await session.execute(_LEXEMES_SQL, {"terms": cleaned})).all()

    # A word can produce several lexemes ("air quality" is one string with
    # two). It counts as known when ANY lexeme it produces is in the index.
    found: dict[str, bool] = {}
    for row in rows:
        found[row.raw] = found.get(row.raw, False) or int(row.df) > 0

    known = [w for w in cleaned if found.get(w)]
    unknown = [w for w in cleaned if not found.get(w)]
    return known, unknown


async def _term_support(session: AsyncSession, lexemes: list[str]) -> dict[str, int]:
    """How many datasets each term shares with its best partner in the query.

    This is the signal document frequency cannot provide. df says how rare a
    word is across 162,243 datasets; support says whether the word has
    anything to do with the OTHER words in this question. See
    `relaxation_order` for what goes wrong without it.

    Support is the PAIRWISE MAXIMUM, not the count against the OR of every
    other term, and the difference decides real cases. Against an OR, a word
    picks up support from the query's own filler: `specific` in "Air quality
    measurements (SO2/NO2/PM10/PM) specific to Delhi" scores 2 against the OR
    and would survive, but its best single partner holds 1. A term earns its
    place by belonging with SOME other term, not by brushing against the union
    of all of them.

    Capped at MIN_SUPPORT, because every value above the threshold is treated
    alike. Grading support instead of thresholding it was measured and is
    WRONG: on "so2 chhattisgarh 2013" the topic word `so2` has support 27
    against `chhattisgarh`'s 105, so ordering by support would give up the
    pollutant and keep the state. Support answers "does this word belong to
    the question", and nothing more.
    """
    pairs = [(i, j) for i in range(len(lexemes)) for j in range(i + 1, len(lexemes))]
    if not pairs:
        return dict.fromkeys(lexemes, 0)

    rows = (
        await session.execute(
            _SUPPORT_SQL,
            {
                "qrys": [lexeme_tsquery([lexemes[i], lexemes[j]], "&") for i, j in pairs],
                "lefts": [i for i, _ in pairs],
                "rights": [j for _, j in pairs],
                "cap": MIN_SUPPORT,
            },
        )
    ).all()

    support = dict.fromkeys(lexemes, 0)
    for row in rows:
        count = int(row.n)
        for index in (int(row.i), int(row.j)):
            term = lexemes[index]
            support[term] = max(support[term], count)
    return support


async def _corpus_stats(session: AsyncSession) -> tuple[int, float]:
    row = (await session.execute(_STATS_SQL)).one_or_none()
    if row is None:
        raise RuntimeError("corpus_stats is empty - run the catalog sync first")
    return int(row.n_docs), float(row.avgdl)


def _state_tsquery(prefer_state: str | None) -> str | None:
    """Turn 'West Bengal' into a tsquery requiring both words."""
    if not prefer_state:
        return None
    cleaned = "".join(c if c.isalnum() else " " for c in prefer_state)
    words = [w.lower() for w in cleaned.split() if w]
    return " & ".join(words) or None


async def _fetch_candidates(
    session: AsyncSession,
    required: list[str],
    scored: list[str],
    state_tsquery: str | None,
) -> tuple[list[Any], int]:
    """Run one AND query and return (rows, total matches before the cap).

    `required` and `scored` are deliberately different sets, and keeping them
    apart is the point of this function.

    FILTERING is what `required` does: the AND tsquery that decides which rows
    come back at all. Relaxation shrinks it, because a query that matches
    nothing is useless.

    SCORING is what `scored` does: the lexemes whose term frequencies are read
    out of `search_vec` for BM25. It stays the FULL set the user asked for,
    even the terms relaxation has dropped.

    Passing the relaxed set to both was a real bug. "illiterate juveniles
    apprehended" drops `illiterate` (it is the commonest of the three), and
    with it gone from scoring too, the one dataset about the education
    background of juveniles became indistinguishable from the 132 others
    merely about juveniles being apprehended - it sorted to 126th and was
    never shown. The word the user cared about most had stopped counting.

    So a relaxed term stops being REQUIRED but keeps being REWARDED: a dataset
    that happens to contain it outranks one that does not. That is the
    ordinary distinction between a filter and a ranking signal, and conflating
    the two is what made relaxation destroy the ranking it was meant to save.
    """
    state_expr = (
        # TEXT_SEARCH_CONFIG, not LEXEME_QUERY_CONFIG: _state_tsquery builds
        # this from the RAW words of a place name, which have not been
        # resolved to lexemes yet and so do still need stemming.
        f"d.search_vec @@ to_tsquery('{TEXT_SEARCH_CONFIG}', :state_tsquery)"
        if state_tsquery
        else "false"
    )
    stmt = text(_CANDIDATES_SQL.format(state_expr=state_expr)).bindparams(
        bindparam("lexemes", type_=ARRAY(Text()))
    )
    params: dict[str, Any] = {
        "lexemes": scored,
        "tsquery": lexeme_tsquery(required, "&"),
        # OR, not AND: an AND of every term is what failed to match in the
        # first place. ts_rank over the OR rises with the number of the
        # user's terms a dataset contains, which is the order the cap wants.
        "rank_tsquery": lexeme_tsquery(scored, "|"),
        "cap": CANDIDATE_CAP,
    }
    if state_tsquery:
        params["state_tsquery"] = state_tsquery

    rows = (await session.execute(stmt, params)).all()
    total = int(rows[0].total_matches) if rows else 0
    return list(rows), total


def _build_candidate(
    row: Any,
    dfs: dict[str, int],
    n_docs: int,
    avgdl: float,
    spelling: dict[str, str] | None = None,
) -> Candidate:
    tfs = {k: int(v) for k, v in _decode_json(row.tfs_json, {}).items()}
    doc_len = int(row.doc_len or 0)
    return Candidate(
        resource_id=row.resource_id,
        title=row.title,
        org=list(row.org or []),
        sector=list(row.sector or []),
        fields=_decode_json(row.fields_json, []),
        doc_len=doc_len,
        confirm_count=int(row.confirm_count or 0),
        # The user's own words, not the stems they produced.
        matched_terms=sorted((spelling or {}).get(t, t) for t in tfs),
        bm25=bm25_score(tfs, dfs, n_docs, doc_len, avgdl),
        confirm_boost=confirm_boost(int(row.confirm_count or 0)),
        state_boost=state_boost(bool(row.mentions_state)),
        coverage=extract_years(row.title),
    )


async def search(request: SearchRequest, session: AsyncSession | None = None) -> SearchResult:
    """Find datasets matching the request's topic terms.

    Relaxes by dropping the least informative term when nothing matches, and
    reports what it dropped. Returns no candidates only when the catalog
    contains none of the terms at all - relaxation cannot rescue a word that
    appears in no dataset.
    """
    if session is not None:
        return await _search(request, session)
    async with session_scope() as owned:
        return await _search(request, owned)


async def _search(request: SearchRequest, session: AsyncSession) -> SearchResult:
    dfs, spelling = await _resolve_terms(session, request.topic_terms)
    if not dfs:
        return SearchResult()

    n_docs, avgdl = await _corpus_stats(session)

    # Co-occurrence support, which df cannot express. Skipped below three
    # terms: with two, the single pair gives both terms the same support, so
    # the ordering it produces is the df ordering and the round trip buys
    # nothing.
    support = await _term_support(session, list(dfs)) if len(dfs) > 2 else None

    # Years leave the AND filter entirely and become a sort tier. See _YEAR.
    # _years_last runs OUTSIDE the support ordering deliberately: a year that
    # is also unsupported is already last, and a year that does co-occur still
    # belongs after the topic words, because a year is never the topic.
    ordered, years = _years_last(relaxation_order(dfs, support))
    state_tsquery = _state_tsquery(request.prefer_state)

    total_terms = len(ordered)
    # A one-term question cannot match two, so the floor never exceeds
    # what was asked for.
    floor = min(MIN_TERMS_MATCHED, total_terms)

    async def fetch_level(level: int) -> tuple[list[Candidate], int]:
        active = ordered[: total_terms - level]
        # `ordered` (every term) is scored; `active` (the surviving ones) is
        # all that is required to match. See _fetch_candidates.
        rows, total = await _fetch_candidates(session, active, ordered, state_tsquery)
        if not rows:
            logger.debug("no matches for %s; relaxing", active)
            return [], 0
        return [_build_candidate(r, dfs, n_docs, avgdl, spelling) for r in rows], total

    def finish(
        candidates: list[Candidate], level: int, total: int, below_floor: bool
    ) -> SearchResult:
        active = ordered[: total_terms - level]
        tier = {c.resource_id: _period_tier(c.coverage, years) for c in candidates}
        # COVERAGE FIRST, then BM25 within each coverage tier.
        #
        # The AND filter was itself a coverage requirement: match every term
        # or do not come back. Relaxation has to weaken it, or nothing
        # matches - but weakening it to NOTHING is what broke the ranking.
        # Once `illiterate` is no longer required, the dataset that does
        # contain it competes on BM25 alone against 132 that do not, and
        # BM25 is a sum: a high term frequency on two words can outscore a
        # complete match on three. It sorted 93rd.
        #
        # So relaxation demotes coverage from a hard filter to the primary
        # sort key rather than discarding it. A dataset containing more of
        # the words the user actually typed ranks above one containing
        # fewer, and BM25 settles the order inside each tier - where every
        # candidate matches the same number of terms and BM25 is comparing
        # like with like, which is when it is trustworthy.
        #
        # It is also the ranking that can be explained: "contains 3 of your
        # 4 words" is something a user can check, and a BM25 float is not.
        candidates.sort(
            key=lambda c: (-tier[c.resource_id], -len(c.matched_terms), -c.score, c.resource_id)
        )
        return SearchResult(
            candidates=candidates[: request.limit],
            terms_used=[spelling.get(t, t) for t in active],
            terms_dropped=[spelling.get(t, t) for t in ordered[total_terms - level :]],
            relaxation_level=level,
            total_matches=total,
            below_floor=below_floor,
        )

    # Relax until the caller's list is FULL, not until something matches.
    #
    # Stopping at the first level that returns anything made a coincidence
    # final. "How many community health centres were functioning in
    # government buildings in 2016" ANDs six terms and matches exactly one
    # dataset - the wrong one, because the right one says "Govt" where the
    # question says "government". One row came back, so relaxation never ran,
    # and the planner was handed a single wrong candidate instead of ten.
    #
    # A long AND matching one row is weaker evidence than a short AND matching
    # fifty: it is as likely to be an accident of vocabulary as an answer.
    # So levels are merged until there are as many candidates as the caller
    # asked for. Merging is only safe because coverage is the primary sort
    # key - a dataset matching every term still ranks above one matching
    # fewer, so filling the tail of the list cannot disturb its head.
    #
    # The threshold is `request.limit` rather than a new constant: returning
    # fewer candidates than the caller asked for, when more exist, is just
    # leaving the planner blind.
    merged: dict[str, Candidate] = {}
    first_total = 0
    deepest = 0
    for level in range(total_terms - floor + 1):
        candidates, total = await fetch_level(level)
        if candidates:
            if not merged:
                first_total = total
            deepest = level
            for candidate in candidates:
                merged.setdefault(candidate.resource_id, candidate)
        if len(merged) >= request.limit:
            break
    if merged:
        return finish(list(merged.values()), deepest, first_total or len(merged), False)

    # Below the floor the surviving term is often noise rather than topic -
    # "...air quality LIKE in Delhi" kept `like` and returned road accidents.
    # Such results are still produced, because FR11 wants the closest
    # datasets listed, but they are marked so no answer is built on them.
    for level in range(total_terms - floor + 1, total_terms):
        candidates, total = await fetch_level(level)
        if candidates:
            logger.info(
                "only matched %s of %s terms; returning closest matches only",
                total_terms - level,
                total_terms,
            )
            return finish(candidates, level, total, True)

    # Every term, including the rarest, matches nothing in the catalog.
    return SearchResult(
        terms_used=[],
        terms_dropped=[spelling.get(t, t) for t in ordered],
        relaxation_level=len(ordered),
        total_matches=0,
    )
