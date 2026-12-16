"""Request and response models.

The shapes are the PRD's. One conversion happens here: TurnResult carries a
table as a list of dicts, while the API specifies columns and rows separately.
Converting at the boundary leaves both sides in the form that suits them.
"""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.orchestrator.types import TurnResult


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1_000)
    session_id: uuid.UUID | None = None
    # Who is running this session. Recorded on the session itself, not just
    # on individual ratings, so a whole conversation can be attributed.
    tester: str | None = Field(default=None, max_length=100)


class DataTable(BaseModel):
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    truncated: bool = False


class SourceOut(BaseModel):
    resource_id: str
    title: str
    url: str


class ClarificationOut(BaseModel):
    question: str
    options: list[str] = Field(default_factory=list)


class FigureOut(BaseModel):
    """A number as shown, beside the exact value behind it.

    The display string is what the answer text contains; `exact` is what
    pandas computed, for a tooltip.
    """

    display: str
    exact: float
    label: str = ""


class PlanOut(BaseModel):
    """The computation an answer was produced by, in the sandbox's own shape.

    Exposed so "inspect in sandbox" can reproduce the answer rather than
    merely open its dataset. Without the filters the sandbox would fetch a
    DIFFERENT set of rows, and the figure shown beside them would not be the
    figure the answer quoted - which is worse than showing nothing, because
    it looks like a contradiction in the engine.

    It is the plan, not the result: `op` is what was asked of pandas, and
    whether pandas could do it is recorded in the response's figures.
    """

    resource_id: str
    op: str = "none"
    column: str | None = None
    group_by: list[str] = Field(default_factory=list)
    filters: dict[str, str] = Field(default_factory=dict)


class RewriteOut(BaseModel):
    """Present only when the COL substituted the words that were searched.

    An answer built on different words than the ones asked is a different
    answer, so the substitution is surfaced rather than hidden. `asked` is
    what the question reduced to; `used` is what the catalog was searched
    with after deterministic retrieval found nothing usable.
    """

    asked: list[str] = Field(default_factory=list)
    used: list[str] = Field(default_factory=list)
    reasoning: str = ""


class ChatResponse(BaseModel):
    session_id: uuid.UUID
    message_id: int | None = None
    type: Literal["answer", "clarification", "out_of_scope", "error"]
    answer: str | None = None
    data: DataTable | None = None
    sources: list[SourceOut] = Field(default_factory=list)
    plan: PlanOut | None = None
    rewrite: RewriteOut | None = None
    clarification: ClarificationOut | None = None
    coverage: str = ""
    figures: list[FigureOut] = Field(default_factory=list)
    # False when the model's prose failed the faithfulness check and a
    # templated summary was substituted. Surfaced so a client can mark it.
    answer_verified: bool = False
    latency_ms: int = 0


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    resource_id: str | None = None
    prompt_version: str | None = None
    # Review needs the verdict beside the answer it was given on.
    rating: int | None = None
    created_at: str | None = None


class SessionSummary(BaseModel):
    """One row of the review list."""

    id: uuid.UUID
    tester: str | None = None
    created_at: str
    last_active_at: str
    turns: int = 0
    rated: int = 0
    liked: int = 0
    disliked: int = 0
    first_question: str | None = None


class SessionListResponse(BaseModel):
    sessions: list[SessionSummary] = Field(default_factory=list)


class SessionMessagesResponse(BaseModel):
    session_id: uuid.UUID
    messages: list[MessageOut] = Field(default_factory=list)


class DatasetOut(BaseModel):
    resource_id: str
    title: str
    org: list[str] = Field(default_factory=list)
    sector: list[str] = Field(default_factory=list)
    coverage: str | None = None
    score: float = 0.0


class DatasetSearchResponse(BaseModel):
    query: str
    terms_used: list[str] = Field(default_factory=list)
    terms_dropped: list[str] = Field(default_factory=list)
    total_matches: int = 0
    exact: bool = True
    datasets: list[DatasetOut] = Field(default_factory=list)


# --- the sandbox: driving the deterministic engine by hand -----------------


class ColumnOut(BaseModel):
    """One column, as the sandbox needs to offer it."""

    id: str
    label: str
    type: str
    numeric: bool
    # False for the plumbing data.gov.in bolts onto nearly every resource
    # (document_id, resource_uuid, serial numbers). Still perfectly valid to
    # filter on - just useless to suggest, so the UI hides it behind a toggle
    # rather than dropping it.
    suggestable: bool


class DatasetDetailResponse(BaseModel):
    resource_id: str
    title: str
    org: list[str] = Field(default_factory=list)
    sector: list[str] = Field(default_factory=list)
    coverage: str | None = None
    source_url: str
    columns: list[ColumnOut] = Field(default_factory=list)


class AggregateRequest(BaseModel):
    """What to compute. The same shape the planner has to produce, by hand."""

    op: Literal["sum", "mean", "min", "max", "count", "none"] = "none"
    column: str | None = None
    group_by: list[str] = Field(default_factory=list, max_length=3)
    filters: dict[str, str] = Field(default_factory=dict)
    max_rows: int = Field(default=5_000, ge=1, le=20_000)


# figures use the SAME FigureOut the chat responses use, deliberately: a
# number shown in the sandbox and the same number quoted in an answer must
# be the same shape, or they cannot be compared.
class AggregateResponse(BaseModel):
    """A computed result that states what it was computed from.

    `coverage`, `rows_used` and `rows_excluded` are part of the result, not
    diagnostics: a mean over 23 of 29 states is a different claim from a mean
    over 29, and only the denominator distinguishes them.
    """

    resource_id: str
    title: str
    source_url: str
    op: str
    column: str | None = None
    group_by: list[str] = Field(default_factory=list)
    filters: dict[str, str] = Field(default_factory=dict)
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    truncated: bool = False
    # The rows the computation RAN ON, as distinct from `rows` above, which is
    # what it produced. For `sum of production split by state` those differ
    # completely: the result is one row per state, the input is every row that
    # survived the filters. Carried in the same response as the figure rather
    # than fetched separately, so "this number, from these rows" is one claim
    # that cannot drift - two requests could see two different fetches.
    input_columns: list[str] = Field(default_factory=list)
    input_rows: list[list[Any]] = Field(default_factory=list)
    input_truncated: bool = False
    figures: list[FigureOut] = Field(default_factory=list)
    coverage: str = ""
    rows_fetched: int = 0
    rows_available: int = 0
    rows_used: int = 0
    rows_excluded: int = 0
    excluded_values: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    cache_hit: bool = False
    latency_ms: int = 0


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody


def to_data_table(rows: list[dict[str, Any]], truncated: bool) -> DataTable | None:
    """Turn a list of dicts into columns plus rows.

    Column order follows first appearance across the rows rather than the
    first row alone, so a row with an extra key does not lose it.
    """
    if not rows:
        return None
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    return DataTable(
        columns=columns,
        rows=[[row.get(c) for c in columns] for row in rows],
        truncated=truncated,
    )


def to_plan(turn: TurnResult) -> PlanOut | None:
    """The turn's plan, when it had one that reached a dataset.

    A clarification has no resource_id and an out-of-scope turn has no plan at
    all, so both return None and the client shows no inspect affordance - an
    inspect link that opens an empty sandbox is worse than no link.
    """
    plan = turn.plan
    if plan is None or not plan.resource_id:
        return None
    aggregation = plan.aggregation
    return PlanOut(
        resource_id=plan.resource_id,
        op=aggregation.op if aggregation else "none",
        column=aggregation.column if aggregation else None,
        group_by=list(aggregation.group_by) if aggregation else [],
        filters=dict(plan.filters or {}),
    )


def to_chat_response(turn: TurnResult) -> ChatResponse:
    return ChatResponse(
        session_id=turn.session_id,
        message_id=turn.message_id,
        type=turn.type,
        answer=turn.answer,
        data=to_data_table(turn.table, turn.truncated_table),
        sources=[
            SourceOut(resource_id=s.resource_id, title=s.title, url=s.url) for s in turn.sources
        ],
        plan=to_plan(turn),
        rewrite=(
            RewriteOut(
                asked=list(turn.rewrite.asked),
                used=list(turn.rewrite.used),
                reasoning=turn.rewrite.reasoning,
            )
            if turn.rewrite
            else None
        ),
        clarification=(
            ClarificationOut(
                question=turn.clarification.question, options=turn.clarification.options
            )
            if turn.clarification
            else None
        ),
        coverage=turn.coverage,
        figures=[FigureOut(display=f.display, exact=f.exact, label=f.label) for f in turn.figures],
        answer_verified=turn.answer_verified,
        latency_ms=turn.latency_ms,
    )


class FeedbackRequest(BaseModel):
    message_id: int
    # A thumbs up or down, nothing in between. The PRD's shape.
    rating: Literal[-1, 1]
    comment: str | None = Field(default=None, max_length=2_000)
    tester: str | None = Field(default=None, max_length=100)


class FeedbackResponse(BaseModel):
    message_id: int
    rating: int
    resource_id: str | None = None
    # True when a thumbs up was turned into a confirmation that the search
    # ranking reads. A thumbs down records the opinion but changes no ranking.
    confirmation_recorded: bool = False
    confirm_count: int | None = None
