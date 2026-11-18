# PRD: data.gov.in Conversational Search v1 (Monolith)

Nov 16, 2026 · @A

## Overview

v1 is a single deployable web service that answers plain-language questions about Indian public data. It finds the right data.gov.in dataset, fetches the rows, computes the result in code and explains it in plain language, with the source cited.

**Problem.** data.gov.in exposes tens of thousands of dataset APIs ([datagovindia on PyPI](https://pypi.org/project/datagovindia/0.2) counts over 80,000), but using them means knowing a resource ID, its field names and the filter syntax. Most people who have a question about rainfall, mandi prices or air quality never get past the search page.

**v1 in one line.** A modular monolith: one GitHub repo, one FastAPI app, Postgres (dataset catalog with vector search, sessions, logs) and Redis (response cache), with the OpenAI API for embeddings, query planning and answer writing.

**Why a monolith first.** One codebase and one deploy keep the focus on getting the core loop right (find dataset, plan, fetch, compute, explain). Each module is written behind a clear interface so it can be split into a service in a later version without a rewrite.

## Goals, non-goals and success metrics

v1 succeeds if it picks the right dataset for at least 80% of a 50-question eval set and never states a number that is not in the fetched data.

**Goals**

1. Answer a data question end to end: dataset found, rows fetched, result computed, answer explained with a citation.
2. Handle follow-ups in the same conversation ("now compare it with Odisha").
3. Ask a clarifying question instead of guessing when the dataset or filters are ambiguous.
4. Run locally with one command (`docker compose up`) and deploy to a single AWS instance.
5. Be observable: every request logged with latency, cache hit, tokens used and errors.

**Non-goals for v1**

- Microservices, queues or async jobs (planned for v3 and v4).
- The full data.gov.in catalog. v1 uses a curated set of 100 to 300 resources from 3 to 5 sectors.
- Charts and visualisations. v1 returns a summary plus a data table.
- User accounts and login. Access is anonymous with per-IP rate limits.
- A mobile app. A minimal web chat page is enough.

**Success metrics**

| Metric | Target | How measured |
| --- | --- | --- |
| Dataset selection accuracy | 80% or more | Eval set, 50 questions with a known correct resource ID |
| Valid query plans | 95% or more | Plans that pass the validator on the first try |
| Numeric faithfulness | 100% | Every number in the answer appears in the computed result |
| Latency, cache hit | p95 under 6 s | `query_logs` table |
| Latency, cache miss | p95 under 15 s | `query_logs` table |
| LLM cost per answered question | Logged, reviewed weekly | Token counts in `query_logs` |

## Users and user stories

The primary user is someone with a factual question about India who does not know which dataset answers it: a student, journalist, researcher or analyst. The secondary audience is recruiters and engineers reviewing the project.

- As a student, I ask "What was the average rainfall in West Bengal from 2010 to 2020?" and get a number, a short explanation and a link to the source dataset.
- As a journalist, I ask a follow-up ("How does that compare with Odisha?") without repeating the context.
- As an analyst, I see the table of rows behind the answer so I can check it.
- As a user with a vague question ("pollution in Delhi"), I am asked which pollutant or time period I mean instead of getting a guess.
- As a user asking something no curated dataset covers, I am told so clearly, with the closest datasets suggested.
- As the builder, I can see per-request logs, tokens and cache hits to debug and control cost.

## Functional requirements

P0 items make v1 shippable; P1 items follow once the core loop works.

| ID | Requirement | Priority |
| --- | --- | --- |
| FR1 | `POST /v1/chat` accepts a message and optional session ID and returns an answer, the data table used and the source dataset (title and link) | P0 |
| FR2 | Dataset discovery: embed the question, retrieve the top 5 catalog entries by vector similarity | P0 |
| FR3 | Query planning: the LLM returns a structured JSON plan (resource ID, filters, fields, sort, limit, aggregation) | P0 |
| FR4 | Plan validation in code: fields and filters must exist in the dataset schema, limits capped; one retry with the error message if invalid | P0 |
| FR5 | Data fetch with a Redis read-through cache (key = resource ID plus hash of params, TTL 24 h) | P0 |
| FR6 | Computation (sum, mean, group by, compare) done in pandas, never by the LLM | P0 |
| FR7 | Answer generation from the computed result only, with source citation and caveats (missing years, units) | P0 |
| FR8 | Conversation memory: last 6 turns used to rewrite follow-ups into standalone questions | P0 |
| FR9 | Clarification: if no candidate scores above threshold or several fit equally, return a clarifying question with options | P0 |
| FR10 | Catalog ingestion CLI: add resource IDs, fetch metadata and sample rows, embed and store | P0 |
| FR11 | Out-of-scope handling: say no curated dataset fits and list the 3 closest | P0 |
| FR12 | Health endpoints: `/healthz` (process up) and `/readyz` (Postgres and Redis reachable) | P0 |
| FR13 | Minimal web chat page served by the app | P1 |
| FR14 | Thumbs up/down feedback stored per answer | P1 |
| FR15 | Streaming the answer text to the client | P1 |

## Architecture

Everything runs in one FastAPI process; Postgres, Redis and the two external APIs sit outside it.

&#91;embedded content: v1 architecture · 6 modules in one app, 4 backing services\]

A question enters through the API routes, finds candidate datasets, gets a validated plan, has its rows fetched (from Redis when cached) and computed in pandas, and only then goes to the LLM to be explained. Each box is a Python package with its own interface, which is what lets v4 lift the OGD client or the LLM steps into separate services.

## External integrations

Two external APIs, each wrapped in its own client module with timeouts, retries and logging, so the rest of the app never calls them directly.

### data.gov.in OGD API

- **Endpoint:** `GET https://api.data.gov.in/resource/{resource_id}` with query params `api-key`, `format=json`, `offset`, `limit` and `filters[<field>]=<value>` ([example calls](https://ftp.eenet.ee/pub/cran/web/packages/datagovindia/readme/README.html)).
- **Key:** register on data.gov.in and copy the key from the My Account page ([guide](https://rdrr.io/cran/datagovindia/f/README.md)). Stored as `DATAGOV_API_KEY`.
- **Known quirks:** the API is per-dataset, paginates by offset and returns inconsistent response envelopes ([notes](https://apify.com/themineworks/india-data-gov-scraper.md)). The client normalises every response to `{records, total, fields}`.
- **Client rules:** 10 s timeout per call, 3 retries with exponential backoff on 5xx and timeouts, page size 500, hard cap of 5,000 rows per query, field names lower-cased and trimmed.
- **Catalog source:** v1 seeds the catalog from a curated list of resource IDs in `catalog/seed.yaml` (sector, title, description). The ingestion CLI fetches a small sample per resource to record field names and types.

### OpenAI API

- **Key:** a dedicated project key used only by this app, stored as `OPENAI_API_KEY`. Set a monthly budget limit on that project in the OpenAI dashboard so leftover credits cannot be overspent.
- **Embeddings:** `text-embedding-3-small` for catalog entries and questions, still OpenAI's standard embedding generation ([guide](https://tech-insider.org/openai-embeddings-api-setup-2026/)). 1,536 dimensions, stored in pgvector.
- **Chat model:** set by `OPENAI_CHAT_MODEL`, never hard-coded. Use the cheapest current GPT model that passes the eval set; check the [models list and changelog](https://developers.openai.com/api/docs/changelog.md) before choosing.
- **API surface:** the Responses API with structured outputs (JSON schema) for the planner. Do not build on the Assistants API, which was retired on 26 Aug 2026 ([source](https://tech-insider.org/openai-embeddings-api-setup-2026/)).
- **Limits per turn:** at most 2 chat calls (planner, answer) plus 1 embedding call; input capped at 6,000 tokens per call; token usage logged per request.

## Data model

Postgres (with the pgvector extension) is the system of record; Redis holds only data that can be rebuilt.

**Postgres tables**

| Table | Key columns | Purpose |
| --- | --- | --- |
| `datasets` | `resource_id` (PK), `title`, `description`, `org`, `sector`, `fields` (jsonb: name, type, sample values), `source_url`, `embedding` (vector 1536), `ingested_at` | The searchable catalog |
| `sessions` | `id` (uuid PK), `created_at`, `last_active_at` | One row per conversation |
| `messages` | `id`, `session_id` (FK), `role`, `content`, `plan` (jsonb), `resource_id`, `created_at` | Chat history and the plan behind each answer |
| `query_logs` | `id`, `message_id` (FK), `latency_ms`, `cache_hit`, `prompt_tokens`, `completion_tokens`, `rows_fetched`, `error`, `created_at` | Debugging, cost and metrics |
| `feedback` | `message_id` (FK), `rating` (-1 or 1), `comment`, `created_at` | P1: answer quality signal |

Add an HNSW index on `datasets.embedding` and an index on `messages(session_id, created_at)`. Schema changes go through Alembic migrations only.

**Redis keys**

| Key pattern | Value | TTL |
| --- | --- | --- |
| `ogd:{resource_id}:{sha256(sorted params)}` | Normalised JSON response | 24 h |
| `rl:{client_ip}:{minute}` | Request counter for rate limiting | 60 s |

If Redis is down, the app logs a warning and calls data.gov.in directly; Redis is never required for correctness.

## API specification

All endpoints are versioned under `/v1` and return JSON; errors use one shape: `{"error": {"code", "message", "request_id"}}`.

| Method and path | Purpose |
| --- | --- |
| `POST /v1/chat` | Ask a question or follow-up; returns an answer or a clarifying question |
| `GET /v1/sessions/{id}/messages` | Conversation history |
| `GET /v1/datasets?q=` | Search the catalog directly (debugging and UI suggestions) |
| `POST /v1/feedback` | P1: rate an answer |
| `GET /healthz`, `GET /readyz` | Liveness and readiness |

**`POST /v1/chat` request**

```json
{
  "session_id": "optional-uuid",
  "message": "Average rainfall in West Bengal from 2010 to 2020?"
}
```

**Response**

```json
{
  "session_id": "uuid",
  "message_id": 1042,
  "type": "answer",
  "answer": "Average annual rainfall in West Bengal over 2010 to 2020 was ...",
  "data": {"columns": ["year", "annual_mm"], "rows": [[2010, 1520.4]], "truncated": false},
  "sources": [{"resource_id": "...", "title": "...", "url": "https://data.gov.in/..."}],
  "clarification": null,
  "latency_ms": 4210
}
```

When `type` is `clarification`, `answer` and `data` are null and `clarification` holds `{"question", "options": []}`. Rows returned to the client are capped at 50.

**Error codes:** 400 invalid input, 404 unknown session, 429 rate limited, 502 data.gov.in error, 503 OpenAI unavailable, 504 upstream timeout.

## LLM design

The LLM chooses and explains; code fetches and computes. Two chat calls per turn keep cost and failure points low.

**Pipeline per turn**

1. Load the last 6 messages of the session.
2. Embed the latest message (with the previous user message appended for follow-ups) and retrieve the top 5 datasets from pgvector.
3. **Planner call:** given the history, the question and the 5 candidates (title, description, fields, sample values), return a plan as structured JSON. The planner also rewrites follow-ups into a standalone question.
4. Validate the plan in code. On failure, retry the planner once with the validation error; on a second failure, return a clarification.
5. Fetch rows through the cached client and run the aggregation in pandas.
6. **Answer call:** given the standalone question and the computed result (max 50 rows), write a 2 to 5 sentence answer with units and caveats.
7. Run the faithfulness check, store the message and log metrics.

**Plan schema (planner output)**

```json
{
  "action": "query | clarify | out_of_scope",
  "standalone_question": "string",
  "resource_id": "string or null",
  "filters": {"state": "West Bengal"},
  "fields": ["year", "annual_mm"],
  "aggregation": {"op": "none | sum | mean | min | max | count", "group_by": ["year"], "column": "annual_mm"},
  "sort": {"column": "year", "order": "asc"},
  "limit": 1000,
  "clarification": {"question": "string", "options": ["string"]},
  "confidence": 0.0
}
```

**Guardrails**

- Validator: `resource_id` must be one of the 5 candidates; every field and filter key must exist in that dataset's schema; `limit` capped at 5,000.
- Confidence below 0.5, or `action` set to `clarify`, returns a clarifying question instead of a guess.
- Faithfulness check: extract numbers from the answer and confirm each appears in the computed result (after rounding). On failure, return the table with a templated summary instead of the LLM text, and log it.
- Prompt-injection hygiene: dataset text and rows go in a clearly delimited data section and are described as data, not instructions.
- Prompts live in `app/llm/prompts/` as versioned files; the prompt version is stored with each message.

**Cost controls:** one planner and one answer call per turn, input capped at 6,000 tokens, catalog embeddings computed once at ingestion, data responses cached for 24 h, and a monthly budget limit on the OpenAI project.

## Non-functional requirements

| Area | Requirement |
| --- | --- |
| Latency | p95 under 6 s on cache hit, under 15 s on cache miss |
| Availability | Best effort, single instance; the app restarts on crash (Docker restart policy) |
| Rate limiting | 20 chat requests per minute per IP, enforced in the app with Redis |
| Security | No secrets in the repo; keys from environment variables; CORS limited to the app's own origin; inputs capped at 1,000 characters |
| Observability | Structured JSON logs with a `request_id` on every line; per-request metrics in `query_logs` |
| Resilience | Timeouts and retries on both external APIs; app keeps working without Redis |
| Data freshness | Cached data.gov.in responses expire after 24 h; catalog re-ingested manually in v1 |
| Cost | OpenAI project budget cap; one small EC2 instance on AWS |
| Maintainability | Each module behind an interface (`catalog`, `ogd_client`, `planner`, `executor`, `answerer`) with unit tests |

## Tech stack, repo structure and config

One GitHub repo, Python 3.12, one Docker image.

| Layer | Choice |
| --- | --- |
| Web framework | FastAPI + Pydantic v2 |
| HTTP client | httpx (async) with tenacity for retries |
| Database | Postgres 16 + pgvector, SQLAlchemy 2.0, Alembic |
| Cache | Redis 7, redis-py (async) |
| Compute | pandas |
| LLM | official `openai` Python SDK |
| Testing | pytest, pytest-asyncio, respx (HTTP mocks) |
| Quality | ruff (lint and format), mypy |
| Packaging | uv or pip-tools, Docker, docker compose |
| CI | GitHub Actions |

**Repo layout**

```text
datagov-chat/
  app/
    main.py            # FastAPI app, routers, middleware
    config.py          # settings from env (pydantic-settings)
    api/               # chat, sessions, datasets, health routes
    catalog/           # vector search over datasets table
    ogd_client/        # data.gov.in client + Redis cache
    llm/
      planner.py
      answerer.py
      prompts/         # versioned prompt files
    executor/          # plan validation + pandas compute
    db/                # models, session, Alembic migrations
    observability/     # logging, request_id, metrics
  catalog/seed.yaml    # curated resource IDs
  scripts/ingest.py    # catalog ingestion CLI
  evals/questions.yaml # eval set
  evals/run_eval.py
  tests/unit/ tests/integration/
  Dockerfile
  docker-compose.yml
  .env.example
  .github/workflows/ci.yml
  README.md
```

**Configuration (environment variables)**

| Variable | Example | Notes |
| --- | --- | --- |
| `OPENAI_API_KEY` | `sk-proj-...` | Dedicated project key; secret |
| `OPENAI_CHAT_MODEL` | set after eval | Never hard-coded |
| `OPENAI_EMBED_MODEL` | `text-embedding-3-small` | Changing it means re-embedding the catalog |
| `DATAGOV_API_KEY` | from data.gov.in account | Secret |
| `DATABASE_URL` | `postgresql+asyncpg://...` | Secret |
| `REDIS_URL` | `redis://redis:6379/0` |  |
| `CACHE_TTL_SECONDS` | `86400` |  |
| `RATE_LIMIT_PER_MIN` | `20` |  |

Locally these live in a gitignored `.env` (with `.env.example` committed). On AWS they come from SSM Parameter Store.

## Testing and evaluation

Tests prove the code works; the eval set proves the answers are right. Both run before every release.

- **Unit tests (CI, every push):** plan validator, cache key builder, response normaliser, pandas aggregations, faithfulness checker, OGD client with mocked HTTP (respx).
- **Integration tests (CI):** spin up Postgres and Redis with docker compose; mock OpenAI and data.gov.in; run `/v1/chat` end to end for answer, clarification and out-of-scope paths.
- **Eval set (manual, costs credits):** 50 questions in `evals/questions.yaml`, each with the correct `resource_id`, expected filters and key facts. `run_eval.py` reports dataset accuracy, plan validity rate, faithfulness pass rate, latency and tokens per question, and saves results to compare runs.
- **Model choice:** run the eval with 2 or 3 candidate chat models and pick the cheapest that meets the targets.
- **Smoke test after deploy:** 5 fixed questions hit the live URL and must return HTTP 200 with a source.

## Deployment

The same docker compose file runs locally and on one AWS EC2 instance in v1; managed services come in a later version.

**Local:** `docker compose up` starts three containers: `app`, `postgres` (pgvector image) and `redis`. `make ingest` loads the curated catalog.

**AWS v1**

- One small EC2 instance (Ubuntu, Docker installed) running the same compose stack; Postgres data on the instance's EBS volume.
- Caddy (or nginx) in front for HTTPS and a domain. It plays the gateway role from the HLD for now; AWS API Gateway is deferred.
- Secrets in SSM Parameter Store, read at startup through the instance's IAM role.
- Nightly `pg_dump` to an S3 bucket for backups.
- Security group: only ports 80 and 443 open publicly; SSH restricted to your IP.

**CI/CD (GitHub Actions):** on push to `main`, run lint and tests, build the image, push to Amazon ECR (or GitHub Container Registry), then SSH to the instance to pull and restart. Tag images with the git SHA so a rollback is one command.

## Milestones

Six one-week milestones; each ends with something runnable and a short build-in-public post.

1. **Foundations:** repo skeleton, docker compose, config, `/healthz` and `/readyz`, data.gov.in client with Redis cache and tests. Spike: confirm what a sample call returns (title, field names, types).
2. **Catalog:** curate 100 to 300 resources across 3 to 5 sectors, ingestion CLI, embeddings in pgvector, `GET /v1/datasets?q=`.
3. **Planning and execution:** planner prompt with structured output, validator with retry, pandas executor; `/v1/chat` returns tables.
4. **Answers and conversation:** answer prompt, sessions and history, follow-up rewriting, clarification and out-of-scope paths.
5. **Quality:** 50-question eval set, faithfulness check, `query_logs`, model comparison, minimal web chat page.
6. **Ship:** EC2 deploy, HTTPS, SSM secrets, CI/CD, backups, README with the architecture diagram, eval results and a demo GIF.

## Risks and open questions

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Dataset field names are cryptic or inconsistent | Planner picks wrong fields | Store sample values per field; add a hand-written description for each curated dataset |
| data.gov.in is slow, rate limited or down | Slow or failed answers | Timeouts, retries, 24 h cache, clear 502/504 errors |
| LLM invents numbers | Wrong answers, lost trust | Compute in pandas; faithfulness check; fall back to the table |
| Similar datasets (different years or sources) | Wrong dataset chosen | Include years and publisher in catalog text; ask a clarifying question when scores are close |
| OpenAI credits run out | App stops answering | Project budget cap, token logging, cheapest model that passes eval |
| Single EC2 instance fails | Downtime, data loss | Nightly backups to S3; move to RDS in a later version |

**Open questions**

- Does a sample data.gov.in call return dataset title and field types, or must these be recorded from the dataset page? (Answer in milestone 1 spike.)
- Which 3 to 5 sectors to curate first? Candidates: rainfall and agriculture, mandi prices, air quality, census and demographics.
- Which chat model to use? Decided by the eval run in milestone 5.
- Should data tables larger than 5,000 rows be supported in v1, or deferred to the async jobs in v3?
