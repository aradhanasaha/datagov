"""The sandbox: drive the deterministic engine by hand, with no model at all.

    GET  /v1/datasets/{resource_id}            the schema, to choose from
    POST /v1/datasets/{resource_id}/aggregate  fetch, validate, compute

WHY THIS IS NOT A SECOND IMPLEMENTATION

These endpoints compose exactly the functions the chat path composes, in the
same order and with the same validators:

    load_schema -> validate_request -> validate_aggregation
                -> fetch_rows -> compute

So the sandbox cannot do anything the planner could not, and - more useful -
cannot FAIL to do anything the planner could. A result here is directly
comparable with a chat answer about the same dataset: if they disagree, the
difference is in the plan, never in the engine.

That makes this the honest way to see the deterministic layer. The chat path
wraps it in two LLM calls that choose the dataset and write the prose; strip
those away and what is left is this, and it is the part that does the work.
It is also the debugging tool: when an answer looks wrong, the question is
whether the planner chose badly or the computation is wrong, and until now
answering that meant writing a throwaway Python script.
"""

import logging
import time
from typing import Any

from fastapi import APIRouter

from app.api.errors import BAD_REQUEST, UNKNOWN_DATASET, UPSTREAM_DATA, ApiError
from app.api.schemas import (
    AggregateRequest,
    AggregateResponse,
    ColumnOut,
    DatasetDetailResponse,
    FigureOut,
)
from app.catalog.search_doc import is_blocked_field
from app.compute.service import compute, validate_aggregation
from app.compute.types import Aggregation, InvalidAggregationError
from app.config import get_settings
from app.db.session import session_scope
from app.llm.answerer import source_url
from app.llm.faithfulness import format_number
from app.ogd_client.fetch import OgdFetchError, fetch_rows
from app.ogd_client.validate import (
    InvalidColumnError,
    UnknownDatasetError,
    load_schema,
    validate_request,
)
from app.search.years import extract_years

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["sandbox"])

# Numeric column types as the catalog records them. `keyword` holds text even
# when it looks like it holds numbers, which is why the UI must be told which
# columns an aggregation may legally use rather than guessing from the values.
_NUMERIC_TYPES = frozenset({"double", "float", "int", "integer", "long", "number"})

# The rows the table shows. The full fetch still feeds the computation - this
# caps what travels to the browser, and the response says when it bit.
MAX_TABLE_ROWS = 200


@router.get("/datasets/{resource_id}", response_model=DatasetDetailResponse)
async def dataset_detail(resource_id: str) -> DatasetDetailResponse:
    """The dataset's real schema, so a person can choose from it.

    Read from the catalog, not from data.gov.in: the sync already stored the
    full field list, so choosing what to compute costs no network call.
    """
    try:
        async with session_scope() as session:
            schema = await load_schema(session, resource_id)
            row = await _catalog_row(session, resource_id)
    except UnknownDatasetError as exc:
        raise ApiError(404, UNKNOWN_DATASET, str(exc)) from exc

    return DatasetDetailResponse(
        resource_id=schema.resource_id,
        title=schema.title,
        org=list(row.get("org") or []),
        sector=list(row.get("sector") or []),
        coverage=str(extract_years(schema.title) or "") or None,
        source_url=source_url(resource_id),
        columns=[
            ColumnOut(
                id=column_id,
                label=schema.display_names.get(column_id, column_id),
                type=schema.column_types[column_id],
                numeric=schema.column_types[column_id] in _NUMERIC_TYPES,
                suggestable=not is_blocked_field(column_id),
            )
            for column_id in schema.column_ids
        ],
    )


async def _catalog_row(session: Any, resource_id: str) -> dict[str, Any]:
    from sqlalchemy import text

    row = (
        await session.execute(
            text("SELECT org, sector FROM datasets WHERE resource_id = :r"),
            {"r": resource_id},
        )
    ).one_or_none()
    return {"org": row.org, "sector": row.sector} if row else {}


@router.post("/datasets/{resource_id}/aggregate", response_model=AggregateResponse)
async def aggregate(resource_id: str, payload: AggregateRequest) -> AggregateResponse:
    """Fetch and compute, exactly as the chat path does after planning."""
    started = time.monotonic()
    settings = get_settings()

    try:
        async with session_scope() as session:
            schema = await load_schema(session, resource_id)
    except UnknownDatasetError as exc:
        raise ApiError(404, UNKNOWN_DATASET, str(exc)) from exc

    aggregation = (
        None
        if payload.op == "none"
        else Aggregation(op=payload.op, column=payload.column, group_by=list(payload.group_by))
    )

    # Validate BEFORE the network call, so a mistake costs nothing and the
    # message can name the columns that do exist.
    try:
        validate_request(schema, filters=payload.filters)
        if aggregation is not None:
            schema.check(aggregation.group_by, "group_by column")
            validate_aggregation(schema, aggregation)
    except (InvalidColumnError, InvalidAggregationError) as exc:
        raise ApiError(400, BAD_REQUEST, str(exc)) from exc

    try:
        fetched = await fetch_rows(
            resource_id,
            filters=payload.filters,
            max_rows=payload.max_rows,
            schema=schema,
            settings=settings,
        )
    except OgdFetchError as exc:
        raise ApiError(502, UPSTREAM_DATA, str(exc)) from exc
    except (InvalidColumnError, UnknownDatasetError) as exc:
        raise ApiError(400, BAD_REQUEST, str(exc)) from exc

    elapsed = int((time.monotonic() - started) * 1000)

    # The rows the computation will run on, capped for transport. Attached to
    # every response including the no-calculation one, where they are also the
    # result - saying "computed from these rows" there costs nothing and keeps
    # one shape for the client.
    input_table = fetched.rows[:MAX_TABLE_ROWS]
    input_columns = list(input_table[0].keys()) if input_table else schema.column_ids

    def envelope(**fields: Any) -> AggregateResponse:
        """Everything true of the request, whatever was computed from it."""
        return AggregateResponse(
            resource_id=resource_id,
            title=schema.title,
            source_url=source_url(resource_id),
            filters=payload.filters,
            cache_hit=fetched.cache_hit,
            rows_fetched=fetched.rows_fetched,
            rows_available=fetched.total_available,
            input_columns=list(input_columns),
            input_rows=[[row.get(c) for c in input_columns] for row in input_table],
            input_truncated=len(fetched.rows) > len(input_table),
            latency_ms=elapsed,
            **fields,
        )

    if aggregation is None:
        # No calculation: the rows themselves are the result, so the result
        # table and the input table are the same rows.
        return envelope(
            op="none",
            columns=list(input_columns),
            rows=[[row.get(c) for c in input_columns] for row in input_table],
            truncated=len(fetched.rows) > len(input_table),
            coverage=f"{fetched.rows_fetched:,} of {fetched.total_available:,} rows fetched",
            rows_used=fetched.rows_fetched,
        )

    try:
        computed = compute(fetched.rows, schema, aggregation)
    except InvalidAggregationError as exc:
        raise ApiError(400, BAD_REQUEST, str(exc)) from exc

    table = computed.table[:MAX_TABLE_ROWS]
    columns = list(table[0].keys()) if table else []

    return envelope(
        op=computed.op,
        column=computed.column,
        group_by=list(computed.group_by),
        columns=columns,
        rows=[[row.get(c) for c in columns] for row in table],
        truncated=len(computed.table) > len(table),
        # Rounded in CODE, with the exact value alongside it - the same
        # contract the chat answers keep, so a figure shown here can be
        # checked against the one quoted there.
        figures=_figures(computed.table, computed.op),
        coverage=computed.coverage,
        rows_used=computed.rows_used,
        rows_excluded=computed.rows_excluded,
        excluded_values=list(computed.excluded_values),
        notes=list(computed.notes) + _fetch_notes(fetched),
    )


def _fetch_notes(fetched: Any) -> list[str]:
    """Say so when the computation saw only part of the matching rows.

    `ComputeResult.coverage` describes the rows it was GIVEN: capped at 5,000
    of 6,409 matching rows it reports "all 5,000 rows", which is true of the
    calculation and misleading about the dataset. The cap is a property of the
    fetch, so compute cannot know about it and the caller has to say it.
    """
    if fetched.total_available <= fetched.rows_fetched:
        return []
    return [
        f"only the first {fetched.rows_fetched:,} of {fetched.total_available:,} "
        f"matching rows were fetched; raise max_rows to include the rest"
    ]


def _figures(table: list[dict[str, Any]], op: str) -> list[FigureOut]:
    """The computed numbers, pre-rounded, each carrying its exact value."""
    out: list[FigureOut] = []
    for row in table:
        value = row.get(op)
        if not isinstance(value, int | float) or isinstance(value, bool):
            continue
        # Everything in the row that is not the figure itself names the group
        # it belongs to, so a grouped result labels each bar with its group.
        skip = {op, "rows_used", "rows_excluded"}
        label = " / ".join(str(v) for k, v in row.items() if k not in skip)
        out.append(FigureOut(label=label or op, display=format_number(value), exact=value))
    return out
