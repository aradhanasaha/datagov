"""Check filters and field selections against a dataset's real schema.

Why this exists, measured against the live API:

    GET /resource/{id}?filters[state]=Punjab      -> 200, total drops to 566
    GET /resource/{id}?filters[nosuchcol]=x       -> 200, total 0

An unknown column name is NOT an error. data.gov.in answers 200 with
status "ok" and zero rows, which is indistinguishable from a genuine "no rows
match your filter". A user would be told "no data for West Bengal" when the
real problem is that the column is called `state_ut` rather than `state`.

The catalog sync already stores every column's id, display name and type in
`datasets.fields`, so the check costs one local lookup and turns a silent
wrong answer into a loud, actionable one.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

# The blocklist lives with search_doc because that is where it was first
# needed. It is really a fact about data.gov.in's response shape, so it
# would sit just as well in this package.
from app.catalog.search_doc import is_blocked_field

_SCHEMA_SQL = text(
    "SELECT resource_id, title, fields::text AS fields_json "
    "FROM datasets WHERE resource_id = :resource_id"
)


# data.gov.in stores some display labels XML-escaped: "Modal_x0020_Price"
# is "Modal Price". Left as-is the label LOOKS like an identifier, and a
# planner asked to write the column id returned `Modal_x0020_Price` instead of
# `modal_price`. Decoding removes the ambiguity at the source rather than
# asking a model to be careful.
_XML_ESCAPE = re.compile(r"_x([0-9A-Fa-f]{4})_")


def decode_field_label(label: str) -> str:
    """Turn 'Modal_x0020_Price' into 'Modal Price'."""
    return _XML_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), label).strip()


class UnknownDatasetError(LookupError):
    """The resource is not in the local catalog."""


class InvalidColumnError(ValueError):
    """A filter or field names a column the dataset does not have."""


@dataclass(frozen=True)
class DatasetSchema:
    """A dataset's columns, as recorded by the catalog sync.

    Rows come back keyed by column `id` (`state`, `modal_price`), while `name`
    is the human-readable label ("State/ UT"). Filters and field selection both
    use the id.
    """

    resource_id: str
    title: str
    column_types: dict[str, str]
    display_names: dict[str, str]

    @property
    def column_ids(self) -> list[str]:
        return sorted(self.column_types)

    @property
    def suggestable_columns(self) -> list[str]:
        """Columns worth offering as guidance.

        Excludes the plumbing data.gov.in bolts onto nearly every resource
        (`document_id`, `resource_uuid`, serial-number columns). They remain
        perfectly VALID to filter on - they are simply useless advice, and
        listing `document_id` among a dataset's numeric columns is noise.

        Blocked is not the same as invalid: these are hidden from suggestions,
        never rejected. Falls back to every column if that would leave nothing.
        """
        offered = [c for c in self.column_ids if not is_blocked_field(c)]
        return offered or self.column_ids

    def describe(self, column_id: str) -> str:
        label = self.display_names.get(column_id, column_id)
        return f"{column_id} ({label})" if label != column_id else column_id

    def _suggest(self, unknown: str) -> list[str]:
        """Columns whose id or label contains the unknown name, case-folded.

        Deliberately simple: a substring hint is enough to spot `state` vs
        `state_ut` without pulling in fuzzy matching.
        """
        needle = unknown.casefold().replace(" ", "").replace("_", "")
        hits = [
            cid for cid in self.column_ids if needle and needle in cid.casefold().replace("_", "")
        ]
        if hits:
            return hits
        return [
            cid
            for cid, label in self.display_names.items()
            if needle and needle in label.casefold().replace(" ", "").replace("/", "")
        ]

    def check(self, column_ids: list[str], what: str) -> None:
        """Raise if any name is not a real column of this dataset."""
        unknown = [c for c in column_ids if c not in self.column_types]
        if not unknown:
            return
        parts = [f"unknown {what} for dataset {self.resource_id}: {', '.join(sorted(unknown))}"]
        for name in sorted(unknown):
            close = self._suggest(name)
            if close:
                parts.append(f"  did you mean: {', '.join(close)}?")
        parts.append(f"  available columns: {', '.join(self.suggestable_columns)}")
        raise InvalidColumnError("\n".join(parts))


def schema_from_fields(resource_id: str, title: str, fields: list[dict[str, Any]]) -> DatasetSchema:
    """Build a schema from a stored `datasets.fields` array."""
    column_types: dict[str, str] = {}
    display_names: dict[str, str] = {}
    for field in fields or []:
        if not isinstance(field, dict):
            continue
        column_id = field.get("id") or field.get("name")
        if not isinstance(column_id, str) or not column_id.strip():
            continue
        column_id = column_id.strip()
        column_types[column_id] = str(field.get("type") or "unknown")
        name = field.get("name")
        display_names[column_id] = (
            decode_field_label(name) if isinstance(name, str) and name.strip() else column_id
        )
    return DatasetSchema(
        resource_id=resource_id,
        title=title,
        column_types=column_types,
        display_names=display_names,
    )


async def load_schema(session: AsyncSession, resource_id: str) -> DatasetSchema:
    """Read one dataset's schema from the local catalog."""
    import json

    row = (await session.execute(_SCHEMA_SQL, {"resource_id": resource_id})).one_or_none()
    if row is None:
        raise UnknownDatasetError(
            f"{resource_id} is not in the local catalog - run the catalog sync, "
            "or check the resource id"
        )
    raw = row.fields_json
    fields = json.loads(raw) if isinstance(raw, str) else (raw or [])
    return schema_from_fields(row.resource_id, row.title, fields)


# Filter values are matched EXACTLY and case-insensitively by data.gov.in
# (measured: commodity=Maize, maize and MAIZE all return 424 rows). There is
# no range syntax, so a date filter can only ever name one specific date.
#
# An invalid VALUE on a valid column is the same trap as an unknown column:
# HTTP 200, zero rows, no error. A planner once sent
# filters[arrival_date]="year to date or latest" - a real column, a nonsense
# value - and the empty result looked like "no data exists".
_DATE_SHAPES = re.compile(r"^(?:\d{1,2}[/-]\d{1,2}[/-]\d{4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{4})$")

_NUMERIC_TYPES = frozenset({"double", "float", "long", "integer", "int"})
_DATE_TYPES = frozenset({"date", "datetime", "timestamp"})


def validate_filter_values(schema: DatasetSchema, filters: Mapping[str, str]) -> None:
    """Reject values that cannot possibly match the column they target.

    Only shape is checked, not membership: the catalog stores column types but
    not the values themselves, so "state=Atlantis" cannot be caught here. What
    CAN be caught is a prose phrase aimed at a date column, or a word aimed at
    a numeric one, which are the mistakes a planner actually makes.
    """
    problems: list[str] = []
    for column, value in filters.items():
        declared = schema.column_types.get(column, "").lower()
        text = str(value).strip()
        if not text:
            problems.append(f"  {schema.describe(column)}: value is empty")
        elif declared in _NUMERIC_TYPES:
            try:
                float(text.replace(",", ""))
            except ValueError:
                problems.append(
                    f"  {schema.describe(column)} holds numbers, but the filter value "
                    f"is {value!r}"
                )
        elif declared in _DATE_TYPES and not _DATE_SHAPES.match(text):
            problems.append(
                f"  {schema.describe(column)} holds dates and matches ONE date exactly "
                f"(there is no range syntax), but the filter value is {value!r}"
            )
    if problems:
        raise InvalidColumnError(
            f"filter values that cannot match, for dataset {schema.resource_id}:\n"
            + "\n".join(problems)
        )


def validate_request(
    schema: DatasetSchema,
    filters: Mapping[str, str] | None = None,
    fields: list[str] | None = None,
) -> None:
    """Reject anything the dataset cannot answer, before any network call."""
    if filters:
        schema.check(list(filters), "filter column")
        validate_filter_values(schema, filters)
    if fields:
        schema.check(list(fields), "field")
