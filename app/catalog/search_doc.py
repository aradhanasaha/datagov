"""Turn a raw /lists record into the row we store and search.

Pure functions only: no network, no database. This is the piece that decides
what text BM25 can ever match on, so it is unit-tested directly.
"""

import re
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


# Field names that data.gov.in bolts onto almost every response. They are API
# plumbing, not anyone's data: `document_id` and `resource_uuid` appear on ~98%
# of resources, and `Sl. No.` is a row counter carrying no meaning.
#
# Why they are removed from search_doc: with no stemming, `document_id` splits
# into the lexemes "document" and "id", which then sit in 98% of the corpus.
# BM25 already ignores such terms (their IDF is ~0), but stage-A candidate
# generation ORs the query terms, so one of these words in a user's question
# turns an index lookup into a full table scan. Measured on 3,000 rows:
#   'refineries | crude'            -> Bitmap Index Scan,    12 rows, 0.1 ms
#   'document | refineries | crude' -> Seq Scan,          2,943 rows, 9.7 ms
#
# Removed from the SEARCH TEXT ONLY. `datasets.fields` keeps the full schema,
# because querying /resource/{id} may still need these columns.
#
# Matching is on the whole field name, never a substring, so a real column
# called "Document Type" is untouched. This list is a judgement call made from
# a sample skewed towards parliamentary questions, and should be revisited once
# the full catalog is synced.
_BLOCKED_FIELD_NAMES = frozenset(
    {
        "documentid",
        "resourceuuid",
        "slno",
        "sno",
        "srno",
        "serialno",
        "serialnumber",
    }
)


def _field_name_key(name: str) -> str:
    """Fold a field name for blocklist comparison.

    Case and punctuation vary across the catalog ("Sl. No.", "Sl.No.",
    "S. No."), so compare on letters and digits alone.
    """
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def is_blocked_field(name: str) -> bool:
    """True when a field name is API plumbing rather than data vocabulary."""
    return _field_name_key(name) in _BLOCKED_FIELD_NAMES


# Postgres's text parser treats a slash-joined phrase as ONE opaque token: it
# classifies "RSPM/PM10" as a file path and emits the single lexeme
# `rspm/pm10`. Neither "rspm" nor "pm10" can then match it, and 31.2% of the
# catalog - 50,635 datasets - has a slash in its searchable text:
#
#     RSPM/PM10              -> 'rspm/pm10'
#     City/Town/Village/Area -> 'city/town/village/area'
#     State/UT-wise          -> 'state/ut-wise'
#
# "State/UT-wise" is one of this catalog's commonest title prefixes, so the
# word `state` could not match the datasets most likely to be about states,
# and the measure names users actually ask for - rspm, pm10 - were unreachable
# in every air-quality dataset in the catalog.
#
# Splitting on the slash costs nothing: it is a separator in every one of
# these, never part of a word.
_JOINED = re.compile(r"[/\\]+")


def split_joined(text: str) -> str:
    """Turn slash-joined phrases into separate words."""
    return _JOINED.sub(" ", text)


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
    """Searchable field names from the record's schema.

    Plumbing columns are dropped here; see _BLOCKED_FIELD_NAMES.
    """
    names: list[str] = []
    for field in record.get("field") or []:
        if not isinstance(field, dict):
            continue
        name = field.get("name") or field.get("id")
        if not isinstance(name, str) or not name.strip():
            continue
        cleaned = name.strip()
        if is_blocked_field(cleaned):
            continue
        names.append(cleaned)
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
    # Last, so every source of text gets it: a slash is a separator here,
    # never part of a word. See split_joined.
    return split_joined(" ".join(unique))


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

    # Single-value columns must be flattened too, not passed through raw. The
    # catalog is not consistent about shape: org_type is a plain string on
    # ~1499 of every 1500 records and a one-element list on the rest (e.g.
    # resource 897867e4-9f22-4599-9c6a-34ff46f80d1c has ["Central"]). Writing
    # a list into a Text column fails the whole batch.
    org_types = _flatten_strings(record.get("org_type"))
    sources = _flatten_strings(record.get("source"))

    return {
        "resource_id": resource_id.strip(),
        "title": titles[0],
        "description": descriptions[0] if descriptions else None,
        "org": _flatten_strings(record.get("org")),
        "org_type": org_types[0] if org_types else None,
        "sector": _flatten_strings(record.get("sector")),
        "source": sources[0] if sources else None,
        "fields": [f for f in (record.get("field") or []) if isinstance(f, dict)],
        "created_at_src": _epoch_to_datetime(record.get("created") or record.get("created_date")),
        "updated_at_src": _epoch_to_datetime(record.get("updated") or record.get("updated_date")),
        "search_doc": search_doc,
    }
