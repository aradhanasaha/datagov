"""Compute aggregations over fetched rows.

Pure: no database, no network, no model. The LLM decides WHAT to compute; this
module decides whether that is possible and then does the arithmetic.

Two checks at two different times, because they catch different things:

  validate_aggregation()  runs BEFORE fetching, against the catalog schema.
                          Rejects a mean on a `keyword` column without
                          downloading anything.

  compute()               runs AFTER fetching, against the actual values.
                          The schema is only a hint - measured on real data, a
                          column declared `double` holds 'NA', '0' and null -
                          so numbers are found by coercion, and whatever fails
                          to coerce is reported rather than quietly dropped.
"""

import logging
from typing import Any

import pandas as pd

from app.compute.types import (
    NUMERIC_OPERATIONS,
    NUMERIC_TYPES,
    OPERATIONS,
    Aggregation,
    ComputeResult,
    InvalidAggregationError,
)
from app.ogd_client.validate import DatasetSchema

logger = logging.getLogger(__name__)

# Distinct unusable values reported back. Enough to tell 'NA' from '-' from
# '' - which are different data problems - without listing thousands.
MAX_EXCLUDED_EXAMPLES = 5


def validate_aggregation(schema: DatasetSchema, aggregation: Aggregation) -> None:
    """Reject what this dataset cannot answer, before any rows are fetched."""
    if aggregation.op not in OPERATIONS:
        raise InvalidAggregationError(
            f"unknown operation {aggregation.op!r}; supported: {', '.join(sorted(OPERATIONS))}"
        )

    if aggregation.op in NUMERIC_OPERATIONS and not aggregation.column:
        raise InvalidAggregationError(f"{aggregation.op} needs a column")

    for column in filter(None, [aggregation.column, *aggregation.group_by]):
        if column not in schema.column_types:
            raise InvalidAggregationError(
                f"unknown column {column!r} for dataset {schema.resource_id}\n"
                f"  available columns: {', '.join(schema.column_ids)}"
            )

    if aggregation.op in NUMERIC_OPERATIONS and aggregation.column:
        declared = schema.column_types[aggregation.column].lower()
        if declared not in NUMERIC_TYPES:
            # suggestable_columns drops API plumbing such as document_id,
            # which is declared `double` but is always null - valid to use,
            # useless to recommend.
            numeric_here = [
                c
                for c in schema.suggestable_columns
                if schema.column_types[c].lower() in NUMERIC_TYPES
            ]
            raise InvalidAggregationError(
                f"cannot take the {aggregation.op} of {schema.describe(aggregation.column)}: "
                f"it holds {declared} values, not numbers\n"
                f"  numeric columns here: {', '.join(numeric_here) or 'none'}"
            )


def _coerce(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Split a column into (numbers, the values that are not numbers).

    `pd.to_numeric` turns '0' into 0 and 'NA' into NaN, which is exactly the
    distinction wanted: a string that means a number is usable, a string that
    means "not available" is not.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    unusable = series[numeric.isna()]
    return numeric, unusable


def _excluded_examples(unusable: pd.Series) -> list[str]:
    seen: list[str] = []
    for value in unusable:
        text = "null" if pd.isna(value) else str(value)
        if text not in seen:
            seen.append(text)
        if len(seen) >= MAX_EXCLUDED_EXAMPLES:
            break
    return seen


def _aggregate(numeric: pd.Series, op: str) -> float | int:
    if op == "sum":
        return float(numeric.sum())
    if op == "mean":
        return float(numeric.mean())
    if op == "min":
        return float(numeric.min())
    if op == "max":
        return float(numeric.max())
    raise InvalidAggregationError(f"unsupported numeric operation {op!r}")


def compute(
    rows: list[dict[str, Any]],
    schema: DatasetSchema,
    aggregation: Aggregation,
) -> ComputeResult:
    """Run the aggregation and report what it was computed from."""
    validate_aggregation(schema, aggregation)

    op = aggregation.op
    column = aggregation.column
    group_by = list(aggregation.group_by)
    rows_input = len(rows)

    if not rows:
        return ComputeResult(
            op=op,
            column=column,
            group_by=group_by,
            notes=["no rows to compute over"],
        )

    frame = pd.DataFrame(rows)
    missing = [c for c in [*group_by, *([column] if column else [])] if c not in frame.columns]
    if missing:
        # The schema promised these columns; the rows did not deliver them.
        raise InvalidAggregationError(f"columns absent from the fetched rows: {', '.join(missing)}")

    # `count` with no column counts rows and excludes nothing.
    if op == "count" and not column:
        return _count_rows(frame, group_by, rows_input)

    assert column is not None
    if op == "count":
        return _count_values(frame, column, group_by, rows_input)

    return _numeric(frame, column, group_by, op, rows_input)


def _count_rows(frame: pd.DataFrame, group_by: list[str], rows_input: int) -> ComputeResult:
    if group_by:
        grouped = frame.groupby(group_by, dropna=False).size().reset_index(name="count")
        table = grouped.to_dict("records")
    else:
        table = [{"count": rows_input}]
    return ComputeResult(
        op="count",
        column=None,
        group_by=group_by,
        table=table,
        rows_input=rows_input,
        rows_used=rows_input,
    )


def _count_values(
    frame: pd.DataFrame, column: str, group_by: list[str], rows_input: int
) -> ComputeResult:
    """Count non-null values of a column. Nulls are reported, not hidden."""
    present = frame[column].notna()
    excluded = int((~present).sum())
    usable = frame[present]
    if group_by:
        grouped = usable.groupby(group_by, dropna=False)[column].size().reset_index(name="count")
        table = grouped.to_dict("records")
    else:
        table = [{"count": int(present.sum())}]
    notes = [] if not excluded else [f"{excluded:,} of {rows_input:,} rows excluded: value is null"]
    return ComputeResult(
        op="count",
        column=column,
        group_by=group_by,
        table=table,
        rows_input=rows_input,
        rows_used=rows_input - excluded,
        rows_excluded=excluded,
        excluded_values=["null"] if excluded else [],
        notes=notes,
    )


def _numeric(
    frame: pd.DataFrame, column: str, group_by: list[str], op: str, rows_input: int
) -> ComputeResult:
    numeric, unusable = _coerce(frame[column])
    excluded = int(len(unusable))
    examples = _excluded_examples(unusable)

    work = frame.assign(_value=numeric)
    usable = work[work["_value"].notna()]
    rows_used = int(len(usable))

    table: list[dict[str, Any]] = []
    notes: list[str] = []

    if rows_used == 0:
        notes.append(
            f"no usable numbers in {column!r}: all {rows_input:,} rows excluded"
            + (f" (values seen: {', '.join(examples)})" if examples else "")
        )
    elif group_by:
        # Per-group counts matter: a total alone hides that one group's figure
        # came from 3 rows while another's came from 80.
        for keys, chunk in work.groupby(group_by, dropna=False):
            key_tuple = keys if isinstance(keys, tuple) else (keys,)
            chunk_usable = chunk[chunk["_value"].notna()]
            row: dict[str, Any] = dict(zip(group_by, key_tuple, strict=True))
            row[op] = _aggregate(chunk_usable["_value"], op) if len(chunk_usable) else None
            row["rows_used"] = int(len(chunk_usable))
            row["rows_excluded"] = int(len(chunk) - len(chunk_usable))
            table.append(row)
        table.sort(key=lambda r: tuple(str(r.get(g, "")) for g in group_by))
    else:
        table = [{op: _aggregate(usable["_value"], op)}]

    if excluded:
        note = f"{excluded:,} of {rows_input:,} rows excluded: value not numeric"
        if examples:
            note += f" (values seen: {', '.join(examples)})"
        notes.append(note)

    return ComputeResult(
        op=op,  # type: ignore[arg-type]
        column=column,
        group_by=group_by,
        table=table,
        rows_input=rows_input,
        rows_used=rows_used,
        rows_excluded=excluded,
        excluded_values=examples,
        notes=notes,
    )
