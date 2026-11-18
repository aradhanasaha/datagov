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
"""

import json
import logging
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.types import Text

from app.db.session import session_scope
from app.search.bm25 import bm25_score, confirm_boost, relaxation_order, state_boost
from app.search.types import Candidate, SearchRequest, SearchResult
from app.search.years import extract_years

logger = logging.getLogger(__name__)

# Upper bound on rows pulled back for scoring. AND keeps candidate sets small
# (measured 1-791 for ordinary topics), but a heavily relaxed query can match
# thousands, and scoring those in Python would be wasted work.
CANDIDATE_CAP = 500

_LEXEMES_SQL = text(
    "WITH lex AS ("
    "  SELECT DISTINCT l.lexeme AS lexeme"
    "  FROM unnest(to_tsvector('simple', :raw)) AS l"
    ") "
    "SELECT lex.lexeme, COALESCE(td.df, 0) AS df "
    "FROM lex LEFT JOIN term_df td ON td.term = lex.lexeme"
)

_STATS_SQL = text("SELECT n_docs, avgdl FROM corpus_stats WHERE id = 1")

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
    "WHERE d.search_vec @@ to_tsquery('simple', :tsquery) "
    "ORDER BY ts_rank(d.search_vec, to_tsquery('simple', :tsquery)) DESC "
    "LIMIT :cap"
)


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


async def _resolve_terms(session: AsyncSession, topic_terms: list[str]) -> dict[str, int]:
    """Normalise the caller's words to Postgres lexemes and look up their df.

    Normalisation is done BY POSTGRES rather than in Python, so the tokens used
    for scoring are exactly the tokens stored in `search_vec`. A Python
    tokeniser would drift from to_tsvector('simple', ...) over hyphens, numbers
    and punctuation, and the mismatch would be silent.
    """
    raw = " ".join(t for t in topic_terms if t and t.strip())
    if not raw.strip():
        return {}
    rows = (await session.execute(_LEXEMES_SQL, {"raw": raw})).all()
    return {row.lexeme: int(row.df) for row in rows}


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
    lexemes: list[str],
    state_tsquery: str | None,
) -> tuple[list[Any], int]:
    """Run one AND query and return (rows, total matches before the cap)."""
    state_expr = (
        "d.search_vec @@ to_tsquery('simple', :state_tsquery)" if state_tsquery else "false"
    )
    stmt = text(_CANDIDATES_SQL.format(state_expr=state_expr)).bindparams(
        bindparam("lexemes", type_=ARRAY(Text()))
    )
    params: dict[str, Any] = {
        "lexemes": lexemes,
        "tsquery": " & ".join(lexemes),
        "cap": CANDIDATE_CAP,
    }
    if state_tsquery:
        params["state_tsquery"] = state_tsquery

    rows = (await session.execute(stmt, params)).all()
    total = int(rows[0].total_matches) if rows else 0
    return list(rows), total


def _build_candidate(row: Any, dfs: dict[str, int], n_docs: int, avgdl: float) -> Candidate:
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
        matched_terms=sorted(tfs),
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
    dfs = await _resolve_terms(session, request.topic_terms)
    if not dfs:
        return SearchResult()

    n_docs, avgdl = await _corpus_stats(session)
    ordered = relaxation_order(dfs)  # rarest first
    state_tsquery = _state_tsquery(request.prefer_state)

    # Drop from the END of `ordered`, i.e. the most common term first.
    for level in range(len(ordered)):
        active = ordered[: len(ordered) - level]
        rows, total = await _fetch_candidates(session, active, state_tsquery)
        if not rows:
            logger.debug("no matches for %s; relaxing", active)
            continue

        candidates = [_build_candidate(r, dfs, n_docs, avgdl) for r in rows]
        candidates.sort(key=lambda c: (-c.score, c.resource_id))
        return SearchResult(
            candidates=candidates[: request.limit],
            terms_used=active,
            terms_dropped=ordered[len(ordered) - level :],
            relaxation_level=level,
            total_matches=total,
        )

    # Every term, including the rarest, matches nothing in the catalog.
    return SearchResult(
        terms_used=[],
        terms_dropped=ordered,
        relaxation_level=len(ordered),
        total_matches=0,
    )
