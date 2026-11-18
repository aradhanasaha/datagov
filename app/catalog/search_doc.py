"""Turn a raw /lists record into the row we store and search.

Pure functions only: no network, no database. This is the piece that decides
what text BM25 can ever match on, so it is unit-tested directly.
"""

from datetime import UTC, datetime
from typing import Any

# Keys whose values are joined into the searchable document, in this order:
#   title, description, organisation names, org type, sectors, field NAMES.
#
# Field *names* are included because GET /lists returns the full schema for
# free, and a human-readable name like "Pre-monsoon Water Level (m)" gives
# BM25 vocabulary the title alone does not. Field *ids* are deliberately left
# out: they are machine slugs that duplicate the names and would inflate term
# frequencies.


def _flatten_strings(value: Any) -> list[str]:
    """Flatten arbitrarily nested lists of strings, dropping empties."""
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, list | tuple):
        out: list[str] = []
        for item in value:
            out.extend(_flatten_strings(item))
        return out
    return [str(value)]


def _epoch_to_datetime(value: Any) -> datetime | None:
    """data.gov.in returns created/updated as unix seconds (sometimes as str)."""
    if value in (None, "", 0, "0"):
        return None
    try:
        return datetime.fromtimestamp(int(value), tz=UTC)
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def field_names(record: dict[str, Any]) -> list[str]:
    """Human-readable field names from the record's schema."""
    names: list[str] = []
    for field in record.get("field") or []:
        if not isinstance(field, dict):
            continue
        name = field.get("name") or field.get("id")
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def build_search_doc(record: dict[str, Any]) -> str:
    """Concatenate the searchable text for one resource."""
    parts: list[str] = []
    parts.extend(_flatten_strings(record.get("title")))
    parts.extend(_flatten_strings(record.get("desc") or record.get("description")))
    parts.extend(_flatten_strings(record.get("org")))
    parts.extend(_flatten_strings(record.get("org_type")))
    parts.extend(_flatten_strings(record.get("sector")))
    parts.extend(field_names(record))

    # Drop exact duplicates while preserving order. The title and description
    # are identical on many data.gov.in records; counting that text twice
    # would double its term frequency for no reason.
    seen: set[str] = set()
    unique: list[str] = []
    for part in parts:
        key = part.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(part)
    return " ".join(unique)


def normalise_record(record: dict[str, Any]) -> dict[str, Any] | None:
    """Map a /lists record onto a `datasets` row.

    Returns None for records we cannot key (missing or blank `index_name`)
    or that have no title. No other filtering happens here: junk-filtering
    rules are deliberately deferred until the full catalog can be inspected
    locally.
    """
    resource_id = record.get("index_name") or record.get("resource_id")
    if not isinstance(resource_id, str) or not resource_id.strip():
        return None

    titles = _flatten_strings(record.get("title"))
    if not titles:
        return None

    search_doc = build_search_doc(record)
    descriptions = _flatten_strings(record.get("desc") or record.get("description"))

    return {
        "resource_id": resource_id.strip(),
        "title": titles[0],
        "description": descriptions[0] if descriptions else None,
        "org": _flatten_strings(record.get("org")),
        "org_type": (record.get("org_type") or None),
        "sector": _flatten_strings(record.get("sector")),
        "source": (record.get("source") or None),
        "fields": [f for f in (record.get("field") or []) if isinstance(f, dict)],
        "created_at_src": _epoch_to_datetime(record.get("created") or record.get("created_date")),
        "updated_at_src": _epoch_to_datetime(record.get("updated") or record.get("updated_date")),
        "search_doc": search_doc,
    }
