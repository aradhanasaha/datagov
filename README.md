# datagov-chat

Plain-language search over [data.gov.in](https://data.gov.in) datasets.

See `PRD data.gov.in Conversational Search v1 (Monolith).md` for the full product spec.

## Where this is

**Step 1 (built): catalog sync.** Pages data.gov.in's catalog listing endpoint
into Postgres and computes the statistics BM25 needs.

**Step 2 (not built): retrieval.** `search(query) -> [candidate]`, the
query-term coverage gate, BM25 scoring, the confirmation boost, the
`/resource/{id}` fetch client, and the CLI that lists candidates and downloads
a selection.

## How discovery works

No LLM is involved in finding datasets. Retrieval is two-stage:

1. **Candidate generation** — Postgres `tsvector` + GIN index over
   `datasets.search_vec`, ORing the query terms and capping the result set.
2. **Scoring** — BM25 computed over just those candidates, using global
   document frequencies from `term_df`.

The split needs `term_df` because **BM25's IDF is corpus-wide**: a term that
looks common inside 200 matched rows may be rare across all 162k, so correct
scores cannot be derived from a candidate subset alone.

User confirmations (a person picking a dataset from the candidate list) are
logged to `confirmations` and counted on `datasets.confirm_count`. They act
**only as a ranking boost**, never as a routing decision.

## Schema

| Table | Purpose |
| --- | --- |
| `datasets` | The catalog. `search_vec` and `doc_len` are Postgres GENERATED columns derived from `search_doc`, so they cannot go stale. |
| `term_df` | Global document frequency per lexeme, rebuilt from `ts_stat()` after each sync. |
| `corpus_stats` | Single row: `n_docs` and `avgdl`. |
| `confirmations` | Append-only log of user picks. Nothing reads it on the request path. |

`search_doc` concatenates title, description, organisation names, org type,
sectors and **field names**. Field names are included because the catalog API
returns each dataset's full schema for free, and a name like
`Pre-monsoon Water Level (m)` gives BM25 vocabulary the title alone lacks.

The text-search configuration (`simple`, i.e. no stemming) is baked into the
generated columns, so changing it requires a migration — which also guarantees
query-time `to_tsquery()` uses the same analyser.

## Setup

Requires Python 3.12 and Docker.

```bash
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # macOS/Linux

cp .env.example .env        # DATAGOV_API_KEY is only needed for step 2
docker compose up -d        # Postgres on host port 5433
.venv/Scripts/python.exe -m alembic upgrade head
```

## Syncing the catalog

```bash
# Bounded smoke run
.venv/Scripts/python.exe -m scripts.sync_catalog --limit 2000

# Full catalog (~162k resources, ~163 requests)
.venv/Scripts/python.exe -m scripts.sync_catalog
```

The sync needs no API key. It pages `GET /lists` with `filters[active]=1` and
`notfilters[source]=visualize.data.gov.in`, upserts on `resource_id`, then
rebuilds `term_df` and `corpus_stats` from the whole catalog.

## Checks

```bash
.venv/Scripts/python.exe -m pytest              # everything
.venv/Scripts/python.exe -m pytest tests/unit   # no database needed
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m mypy app scripts
```

### The test database

Integration tests never touch the real catalog. They run against a separate
`datagov_test` database in the same Postgres container, which is created,
migrated and seeded automatically on first use from
`tests/fixtures/catalog.json` - 126 real data.gov.in records covering the
topics the tests exercise. A fresh checkout can therefore run them without
first spending twenty minutes syncing 162k rows.

Writes additionally go through a `rollback_session` fixture, so even the test
database is unchanged after a run.

Why this matters: an earlier version wrote test confirmations into the real
`confirmations` log and inflated a real `confirm_count`, which is ranking data.
If a counter ever looks wrong, it can be rebuilt from the log:

```sql
UPDATE datasets d SET confirm_count =
  (SELECT count(*) FROM confirmations c WHERE c.resource_id = d.resource_id);
```

## Notes on the data.gov.in API

Verified against the live endpoint, 2026-11-16 to 2026-11-18:

- `GET https://api.data.gov.in/lists` reports ~162k active resources and works
  **without** an API key. `GET /resource/{resource_id}` does require one.
- **There is no free-text search.** A `q=` parameter is silently ignored.
  `filters[title]=<terms>` matches whole tokens, case-insensitively, with no
  stemming, and ORs multiple terms — so adding words widens the result set
  rather than narrowing it. Useful as a recall generator, not as a search.
- `filters[sector]=<name>` works, so whole sectors can be pulled.
- **Set a User-Agent.** data.gov.in stalls requests carrying httpx's default
  `python-httpx/...` UA until they time out; any other value answers in under a
  second. `build_http_client()` handles this — use it instead of constructing
  `httpx.AsyncClient` directly.
- The catalog contains user-uploaded junk (e.g. titles like
  `Nimish_58-mydata-1480482173`). No junk filters are applied yet beyond
  `active` and the `notfilters[source]` exclusion; the intent is to load the
  full catalog first and derive filters from what is actually there.
