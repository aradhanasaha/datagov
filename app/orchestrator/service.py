"""One conversational turn, wiring all five stages together.

    question -> search -> plan -> fetch -> compute -> answer

Two LLM calls per turn, which is the PRD's budget: one planner, one answerer.
Nothing here does arithmetic or retrieval itself; it sequences the modules that
do, persists the turn, and records what it cost.

Follow-ups work by carrying the previous turn's dataset forward as a labelled
candidate ALONGSIDE fresh search results, so the planner either continues with
it or switches, in a single call. The alternative - replanning against the old
dataset and re-searching if that failed - would cost a second planner call on
every genuine change of subject.
"""

import logging
import time
import uuid
from dataclasses import dataclass, field

from app.compute.service import compute
from app.compute.types import InvalidAggregationError
from app.config import Settings, get_settings
from app.db.session import session_scope
from app.llm.answerer import source_url, write_answer
from app.llm.col import rewrite_query
from app.llm.planner import plan_query
from app.llm.types import (
    MissingOpenAIKeyError,
    Plan,
    PlannerError,
    PreviousTurn,
    TokenUsage,
)
from app.ogd_client.fetch import fetch_rows
from app.ogd_client.validate import InvalidColumnError, UnknownDatasetError, load_schema
from app.orchestrator.history import (
    HISTORY_TURNS,
    ensure_session,
    log_turn,
    previous_turn,
    recent_messages,
    save_turn,
)
from app.orchestrator.types import QueryRewrite, Source, TurnResult
from app.search.assess import assess
from app.search.confirm import _FILLER
from app.search.service import search
from app.search.types import Candidate, SearchRequest, SearchResult

logger = logging.getLogger(__name__)

# Rows handed back to a client. The PRD's number: enough to check the working,
# not so many that a response becomes a download.
MAX_TABLE_ROWS = 50

# Rows downloaded before computing. Below the PRD's 5,000 hard cap.
MAX_FETCH_ROWS = 5_000


# Words that describe HOW to answer, not WHAT to look for. They belong to the
# planner's aggregation, exactly as filter values belong to its filters.
#
# Stripping them matters more than it looks. Relaxation keeps the rarest term
# because rare usually means informative - but "compare" appears in ONE of
# 162,243 datasets, so a question ending "...compare with Karnataka?" had
# `compare` treated as its most valuable word and retrieved an unrelated
# health-indicators dataset that happened to contain it.
_OPERATION_WORDS = frozenset(
    {
        # asking
        "how",
        "what",
        "which",
        "when",
        "where",
        "who",
        "whom",
        "whose",
        "why",
        "does",
        "do",
        "did",
        "was",
        "were",
        "be",
        "been",
        "can",
        "could",
        "should",
        "would",
        "will",
        "tell",
        "list",
        # calculating
        "average",
        "avg",
        "mean",
        "median",
        "total",
        "sum",
        "count",
        "number",
        "many",
        "much",
        "compare",
        "compared",
        "comparison",
        "versus",
        "vs",
        "difference",
        "between",
        "highest",
        "lowest",
        "maximum",
        "minimum",
        "max",
        "min",
        "top",
        "bottom",
        "rank",
        "ranked",
        "trend",
        "change",
        "growth",
        "rate",
        "per",
        # pointing
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "there",
        "here",
        "now",
        "then",
        "also",
        "same",
        "other",
        "another",
    }
)


def search_terms(question: str) -> list[str]:
    """Strip filler and operation words from a raw question to get topic terms.

    The deterministic pre-split that sequencing B relies on. It remains crude:
    a filter VALUE such as "onion" or "Maharashtra" still survives, and those
    live in the rows rather than the catalog metadata, so they can pull
    retrieval toward the wrong dataset. Relaxation mitigates it, imperfectly.
    """
    words = [w for w in "".join(c if c.isalnum() else " " for c in question).split() if w]
    kept = [
        w for w in words if w.casefold() not in _FILLER and w.casefold() not in _OPERATION_WORDS
    ]
    return kept or words


@dataclass(frozen=True)
class RewriteAttempt:
    """What one COL attempt cost, and whether it changed anything.

    `result` is set only when the rewrite BEAT the original search. `usage` is
    set whenever the model was called, accepted or not - a declined rewrite
    still spent tokens, and a path that drops them makes the turn
    under-report what it cost.
    """

    usage: TokenUsage = field(default_factory=TokenUsage)
    result: SearchResult | None = None
    terms: list[str] = field(default_factory=list)
    original_terms: list[str] = field(default_factory=list)
    reasoning: str = ""

    @property
    def accepted(self) -> bool:
        return self.result is not None


def _is_better(new: SearchResult, old: SearchResult) -> bool:
    """CONSTRAINT 5: the rewrite must win on the deterministic scoreboard.

    "Better" is judged by the scoring that was already there, in order:

      1. Having candidates at all beats having none.
      2. Clearing the coverage floor beats not clearing it.
      3. A lower relaxation level beats a higher one - fewer of the asker's
         words had to be given up.

    Total matches is deliberately NOT a tiebreaker. A rewrite that matches
    more datasets has usually got broader, not better, and broadening is what
    a rewrite is most likely to do by accident.
    """
    if not new.candidates:
        return False
    if not old.candidates:
        return True
    if old.below_floor != new.below_floor:
        return not new.below_floor
    return new.relaxation_level < old.relaxation_level


async def _maybe_rewrite(
    question: str,
    terms: list[str],
    result: SearchResult,
    settings: Settings,
) -> RewriteAttempt:
    """One COL attempt. An empty attempt is the common case, by design.

    `result` comes back unset when the COL is off, when retrieval was good
    enough, when the model declined, when too few of its words exist in the
    index, or when the rewritten search did not beat the original. Every one
    of those leaves deterministic retrieval in charge of the answer - but the
    ones that reached the model still report their tokens.
    """
    if not settings.col_enabled:
        return RewriteAttempt()

    verdict = assess(result, len(terms))
    if verdict.verdict != "empty" and not (
        settings.col_fire_on == "weak" and verdict.verdict == "weak"
    ):
        return RewriteAttempt()

    logger.info("col firing on %s: %s", verdict.verdict, "; ".join(verdict.reasons))

    try:
        async with session_scope() as session:
            rewrite = await rewrite_query(question, terms, session, settings)
    except (PlannerError, MissingOpenAIKeyError) as exc:
        # A failed rewrite must never fail the turn. Deterministic retrieval
        # already produced something; this was an attempt to improve it. The
        # tokens are unknowable here, so this is the one path that cannot
        # report them.
        logger.warning("col rewrite failed, keeping the original search: %s", exc)
        return RewriteAttempt()

    spent = RewriteAttempt(usage=rewrite.usage)
    if rewrite.declined or not rewrite.is_usable:
        return spent

    retried = await search(
        SearchRequest(topic_terms=rewrite.terms, limit=settings.planner_max_candidates)
    )
    if not _is_better(retried, result):
        logger.info("col rewrite %s did not beat the original search", rewrite.terms)
        return spent

    return RewriteAttempt(
        usage=rewrite.usage,
        result=retried,
        terms=rewrite.terms,
        original_terms=terms,
        reasoning=rewrite.reasoning,
    )


def _combine(previous: PreviousTurn | None, candidates: list[Candidate]) -> list[Candidate]:
    """Put the previous dataset at the head of the candidate list.

    Only if it is not already there. Being first does not make the planner
    choose it; it makes continuing an option the planner can state.
    """
    if previous is None:
        return candidates
    if any(c.resource_id == previous.resource_id for c in candidates):
        return candidates
    carried = Candidate(
        resource_id=previous.resource_id,
        title=previous.title or previous.resource_id,
        org=[],
        sector=[],
        fields=[],
        doc_len=0,
        confirm_count=0,
        matched_terms=[],
        bm25=0.0,
        confirm_boost=0.0,
        state_boost=0.0,
    )
    return [carried, *candidates]


async def _hydrate(previous: PreviousTurn | None, candidates: list[Candidate]) -> list[Candidate]:
    """Give the carried-forward dataset its real schema.

    It arrives from history with no columns, and the planner cannot write a
    filter against columns it cannot see.
    """
    if previous is None:
        return candidates
    out: list[Candidate] = []
    for candidate in candidates:
        if candidate.resource_id == previous.resource_id and not candidate.fields:
            try:
                async with session_scope() as session:
                    schema = await load_schema(session, candidate.resource_id)
            except (UnknownDatasetError, Exception):  # noqa: B014 - best effort
                out.append(candidate)
                continue
            out.append(
                Candidate(
                    resource_id=candidate.resource_id,
                    title=schema.title or candidate.title,
                    org=candidate.org,
                    sector=candidate.sector,
                    fields=[
                        {"id": cid, "name": schema.display_names.get(cid, cid), "type": ctype}
                        for cid, ctype in schema.column_types.items()
                    ],
                    doc_len=candidate.doc_len,
                    confirm_count=candidate.confirm_count,
                    matched_terms=candidate.matched_terms,
                    bm25=candidate.bm25,
                    confirm_boost=candidate.confirm_boost,
                    state_boost=candidate.state_boost,
                    coverage=candidate.coverage,
                )
            )
        else:
            out.append(candidate)
    return out


def _total_usage(*usages: TokenUsage) -> TokenUsage:
    return TokenUsage(
        input_tokens=sum(u.input_tokens for u in usages),
        output_tokens=sum(u.output_tokens for u in usages),
        reasoning_tokens=sum(u.reasoning_tokens for u in usages),
    )


async def _persist(
    session_id: uuid.UUID, question: str, result: TurnResult, dataset_title: str
) -> TurnResult:
    """Save the turn and its metrics. Failures are saved too."""
    async with session_scope() as session:
        message_id = await save_turn(session, session_id, question, result, dataset_title)
        await log_turn(session, session_id, message_id, result)
    return TurnResult(**{**result.__dict__, "message_id": message_id})


async def answer_question(
    question: str,
    session_id: uuid.UUID | None = None,
    settings: Settings | None = None,
) -> TurnResult:
    """Run one turn end to end. Never raises for an expected failure."""
    settings = settings or get_settings()
    started = time.monotonic()

    async with session_scope() as session:
        session_id = await ensure_session(session, session_id)
        history = await recent_messages(session, session_id, HISTORY_TURNS)
    previous = previous_turn(history)

    def elapsed() -> int:
        return int((time.monotonic() - started) * 1000)

    # Declared here, before failure() closes over them, so a turn that dies
    # after a rewrite still reports what the rewrite cost. A token spent and
    # not counted is the one that makes a budget wrong.
    col_usage = TokenUsage()
    shown_rewrite: QueryRewrite | None = None

    def failure(message: str, plan: Plan | None = None, usage: TokenUsage | None = None):  # type: ignore[no-untyped-def]
        return TurnResult(
            session_id=session_id,
            type="error",
            question=question,
            error=message,
            plan=plan,
            rewrite=shown_rewrite,
            latency_ms=elapsed(),
            usage=_total_usage(col_usage, usage or TokenUsage()),
        )

    # --- 1. search ---------------------------------------------------------
    terms = search_terms(question)
    result = await search(SearchRequest(topic_terms=terms, limit=settings.planner_max_candidates))

    # --- 1b. the COL, only on what deterministic search could not answer ----
    attempt = await _maybe_rewrite(question, terms, result, settings)
    col_usage = attempt.usage
    if attempt.result is not None:
        result = attempt.result
        shown_rewrite = QueryRewrite(
            asked=attempt.original_terms, used=attempt.terms, reasoning=attempt.reasoning
        )

    # Nothing cleared the coverage floor, and there is no previous dataset to
    # fall back on: the question cannot be answered from this catalog. Say so
    # with the closest datasets, and spend NOTHING - no planner call is made.
    if result.below_floor and previous is None:
        closest = [
            Source(c.resource_id, c.title, source_url(c.resource_id)) for c in result.candidates[:3]
        ]
        turn = TurnResult(
            session_id=session_id,
            type="out_of_scope",
            question=question,
            answer=(
                "No dataset in the catalog covers that question. "
                + (
                    "The closest matches are listed, but they are unlikely to answer it."
                    if closest
                    else ""
                )
            ).strip(),
            sources=closest,
            coverage=(
                f"Matched only {len(result.terms_used)} of "
                f"{len(result.terms_used) + len(result.terms_dropped)} search terms."
            ),
            rewrite=shown_rewrite,
            latency_ms=elapsed(),
            usage=col_usage,
        )
        return await _persist(session_id, question, turn, "")

    candidates = await _hydrate(previous, _combine(previous, result.candidates))

    # --- 2. plan -----------------------------------------------------------
    try:
        plan = await plan_query(question, candidates, settings=settings, previous=previous)
    except PlannerError as exc:
        logger.warning("planner rejected its own output: %s", exc)
        return await _persist(session_id, question, failure(str(exc)), "")
    except Exception as exc:  # pragma: no cover - network/credentials
        logger.exception("planner call failed")
        return await _persist(session_id, question, failure(f"planner failed: {exc}"), "")

    if plan.action == "clarify":
        turn = TurnResult(
            session_id=session_id,
            type="clarification",
            question=question,
            clarification=plan.clarification,
            plan=plan,
            latency_ms=elapsed(),
            rewrite=shown_rewrite,
            usage=_total_usage(col_usage, plan.usage),
        )
        return await _persist(session_id, question, turn, "")

    if not plan.is_actionable:
        turn = TurnResult(
            session_id=session_id,
            type="out_of_scope",
            question=question,
            answer="No dataset in the catalog can answer that question.",
            plan=plan,
            latency_ms=elapsed(),
            rewrite=shown_rewrite,
            usage=_total_usage(col_usage, plan.usage),
        )
        return await _persist(session_id, question, turn, "")

    assert plan.resource_id is not None

    # --- 3. fetch ----------------------------------------------------------
    try:
        async with session_scope() as session:
            schema = await load_schema(session, plan.resource_id)
        fetched = await fetch_rows(
            plan.resource_id,
            filters=plan.filters,
            max_rows=MAX_FETCH_ROWS,
            schema=schema,
            settings=settings,
        )
    except (InvalidColumnError, UnknownDatasetError) as exc:
        return await _persist(session_id, question, failure(str(exc), plan, plan.usage), "")
    except Exception as exc:  # pragma: no cover - network
        logger.exception("fetch failed")
        return await _persist(
            session_id, question, failure(f"fetch failed: {exc}", plan, plan.usage), ""
        )

    # --- 4. compute --------------------------------------------------------
    if plan.aggregation is None:
        # No calculation asked for: the rows themselves are the answer.
        table = fetched.rows[:MAX_TABLE_ROWS]
        turn = TurnResult(
            session_id=session_id,
            type="answer",
            question=question,
            answer=(
                f"{fetched.total_available:,} matching rows from {schema.title}. "
                f"The first {len(table):,} are shown."
            ),
            table=table,
            truncated_table=len(fetched.rows) > len(table),
            sources=[Source(plan.resource_id, schema.title, source_url(plan.resource_id))],
            coverage=f"{fetched.rows_fetched:,} of {fetched.total_available:,} rows fetched",
            plan=plan,
            answer_verified=True,
            rows_fetched=fetched.rows_fetched,
            cache_hit=fetched.cache_hit,
            latency_ms=elapsed(),
            rewrite=shown_rewrite,
            usage=_total_usage(col_usage, plan.usage),
        )
        return await _persist(session_id, question, turn, schema.title)

    try:
        computed = compute(fetched.rows, schema, plan.aggregation)
    except InvalidAggregationError as exc:
        return await _persist(
            session_id, question, failure(str(exc), plan, plan.usage), schema.title
        )

    # --- 5. answer ---------------------------------------------------------
    try:
        answer = await write_answer(
            plan.standalone_question or question,
            computed,
            plan.resource_id,
            schema.title,
            rows_available=fetched.total_available,
            truncated=fetched.truncated,
            settings=settings,
        )
    except Exception as exc:  # pragma: no cover - network
        logger.exception("answerer call failed")
        return await _persist(
            session_id,
            question,
            failure(f"answerer failed: {exc}", plan, plan.usage),
            schema.title,
        )

    table = computed.table[:MAX_TABLE_ROWS]
    turn = TurnResult(
        session_id=session_id,
        type="answer",
        question=question,
        answer=answer.text,
        table=table,
        truncated_table=len(computed.table) > len(table),
        sources=[Source(plan.resource_id, schema.title, answer.source_url)],
        coverage=answer.coverage,
        figures=answer.figures,
        plan=plan,
        rewrite=shown_rewrite,
        answer_verified=answer.is_verified,
        rows_fetched=fetched.rows_fetched,
        cache_hit=fetched.cache_hit,
        latency_ms=elapsed(),
        usage=_total_usage(col_usage, plan.usage, answer.usage),
    )
    return await _persist(session_id, question, turn, schema.title)
