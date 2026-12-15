# datagov-chat

Plain-language questions about Indian public data, answered from
[data.gov.in](https://data.gov.in) with the source cited and the working shown.

```
"What is the average mandi price in Maharashtra?"

  The average mandi price in Maharashtra is 3,084.99.
  Computed from all 269 rows.
  Source: Current Daily Price of Various Commodities from Various Markets (Mandi)
```

The catalog holds **162,243 datasets**. Finding the right one is the hard part,
and this project is mostly about how that is done.

---

## The idea: deterministic first, LLM only for language

Most "chat with your data" systems hand the whole problem to a model. This one
gives the model exactly two jobs — both of them language jobs — and does
everything else in code that can be tested, measured and explained.

```
question
   │
   ├─ 1. SEARCH      BM25 over a local Postgres index          no model
   ├─ 2. PLAN        choose a dataset, bind real columns       LLM call 1
   ├─ 3. FETCH       data.gov.in, schema-validated first       no model
   ├─ 4. COMPUTE     pandas: sum / mean / min / max / count    no model
   └─ 5. ANSWER      write prose from the computed result      LLM call 2
```

**The model never sees a data row and never does arithmetic.** It picks a
dataset from candidates it is shown, and it turns a computed table into a
sentence. Everything between is deterministic.

### Why that is not just a preference

Three things fall out of it that a model-driven pipeline cannot easily have:

**Nothing the model proposes reaches the outside world unchecked.** Every plan
passes the same validators that guard the hand-written paths — the resource id
must be one it was shown, every filter column must exist in the dataset's real
schema, and an aggregation must suit the column's type. A hallucinated column
is rejected before a request is made. This fires in practice: the planner has
returned `Modal_x0020_Price` and `actual_generation (ACTUAL GENERATION)
[double]` where a column id was required, and both were caught.

**Every number can be traced.** Figures are rounded to two decimals **in code**
before the prompt is built, so the model copies a value rather than producing
one. Then every number in the finished prose is checked against the computed
result; if one cannot be accounted for, the prose is **discarded** and a
templated summary takes its place. Not a warning — an answer that shows a
fabricated number alongside a caveat still shows the number.

**Partial data says so.** Unusable values are excluded and reported, per group
as well as in total, because a mean over 23 of 29 states is a different claim
from a mean over 29 and the faithfulness check cannot tell them apart.

### Retrieval, concretely

Candidate generation is an **AND** over a GIN-indexed `tsvector`, not an OR.
Measured on the full catalog:

```
'rainfall | district'   Seq Scan,          81,292 rows,   1,304 ms
'rainfall & district'   Bitmap Index Scan,     15 rows,       9.6 ms
```

When too little matches, terms are dropped **least-informative first**, using
document frequencies the sync precomputes. There is a floor: at least two
matched terms, whatever the question's length. Below it the system returns
"no dataset fits" with the closest matches and **spends nothing** — no LLM call
is made at all.

That floor exists because one term is not enough signal. `compare` appears in
1 of 162,243 datasets, so relaxing to a single term once made
*"how does that compare with Karnataka?"* retrieve a health-indicators dataset
that happened to contain the word.

Ranking is BM25 computed in Python over the candidate set, using **global**
document frequencies from a `term_df` table — IDF is corpus-wide and cannot be
derived from a subset. A human confirmation adds a logarithmic boost that can
nudge the order but never swamp relevance.

---

## The eval set builds itself from real sessions

The second idea. Measuring a retrieval system needs questions with known-correct
answers, and both usual ways of getting them are flawed:

- **Questions written from datasets** echo the dataset's own vocabulary. They
  measure regression, not capability. That is `evals/questions_set_a.yaml`, and
  the file says so in its header.
- **Questions written by hand** are slow and are still one person's guess at
  what people ask.

So the real eval set is **harvested, not authored**. A rating already contains
everything a ground-truth label needs:

```
thumbs UP   on an answer  =  this question SHOULD reach that dataset
thumbs DOWN on an answer  =  this question should NOT reach that dataset
```

```bash
python -m evals.from_sessions          # ratings  -> evals/questions_set_b.yaml
python -m evals.run_eval --stage plan  # run it, write a timestamped result
python -m evals.run_eval --compare evals/results/<earlier>.json
```

Negatives are the part no dataset-derived set can produce at all: a person saw
the answer and said it was wrong. Every session makes the measurement sharper,
and `/sessions` is where you read what people actually asked.

The runner reports **retrieval and planning separately**, because a single
accuracy number cannot say whether search failed to offer the right dataset or
the planner was shown it and chose otherwise — and those have different fixes.

### Where it actually stands

Honest numbers on set A, 20 questions, against the PRD's targets:

| | 30 Nov | now | target |
|---|---|---|---|
| expected dataset offered | 45% | **55%** | — |
| planner then chose it | 20% | **50%** | 80% |
| plan validity | 45% | **55%** | 95% |
| filters correct | 60% | **80%** | — |
| latency p95 | 12.8 s | **5.0 s** | 6 s |

**It does not meet its targets yet.** Retrieval is now almost the *only*
failure: 9 of set A's 10 remaining misses are questions where search never
offers the right dataset, because relaxation still keeps rare-but-meaningless
words over real topic words. Once the right dataset is offered, the planner
picks it 10 times out of 11.

Everything in that table was measured by the runner in this repo, and every
change above was measured before and after.

### A set that measures how people actually type

Set A's questions are written out in full. Testers type `mandi prices
maharashtra`. That gap is itself measurable, so `questions_set_t.yaml` is set A
rephrased the way people type, with identical ground truth — and it found a
failure set A could not see:

| set A phrasing | set T phrasing | |
|---|---|---|
| 0% | **25%** | asked to clarify |
| 90% | 55% | produced an actionable plan |

The planner was not hedging about *which dataset*. It was hedging about which
**slice** — "which commodity, and which year?" — on questions where one
dataset was already the clear answer. A detail the question leaves out is not
missing, it is unrestricted, and the answer already states which rows it used.
Teaching the prompt that (`planner_v3.md`, rules 13–16) moved set T's
clarification rate from 25% to 5% and its actionable rate from 55% to 75%,
and improved set A by 15 points at the same time.

Refusal survived the change, which was the thing to check: on both sets the
planner still says "no dataset fits" rather than answering from candidates
that do not contain the right one.

---

## Running it

```bash
cp .env.example .env     # add DATAGOV_API_KEY and OPENAI_API_KEY
docker compose up -d     # app + Postgres + Redis
docker compose exec app python -m alembic upgrade head
docker compose exec app python -m scripts.sync_catalog   # ~13 min, 162k rows
```

Then:

| | |
|---|---|
| `http://localhost:8000` | ask questions, rate answers |
| `http://localhost:8000/sessions` | review collected test sessions |
| `http://localhost:8000/docs` | the API |

Without Docker: Python 3.12, `pip install -r requirements.txt`,
`uvicorn app.main:app`.

### Command line

```bash
python -m scripts.sync_catalog [--limit N]    # build the catalog
python -m scripts.search_catalog annual rainfall --state "West Bengal"
python -m scripts.fetch_dataset mandi price --pick 1 --filter state=Punjab
python -m scripts.ask                          # interactive, follow-ups keep context
```

### Checks

```bash
pytest                    # 365 tests; integration ones use a separate seeded database
ruff check . && mypy app scripts evals
```

---

## Layout

| | |
|---|---|
| `app/catalog/` | sync 162k datasets, build the search document, compute `term_df` |
| `app/search/` | BM25, AND candidate generation, relaxation, confirmations |
| `app/ogd_client/` | fetch rows; validate filter columns **and values** first |
| `app/compute/` | five aggregations that report their own coverage |
| `app/llm/` | planner, answerer, faithfulness check, versioned prompts |
| `app/orchestrator/` | one turn across all five stages, sessions, history |
| `app/api/`, `app/web/` | FastAPI routes and the chat and review pages |
| `evals/` | question sets, the runner, the session harvester |

---

## Notes for anyone reading the code

A few decisions that are deliberate and would otherwise look odd:

- **`messages.resource_id` has no foreign key** to `datasets`. History is
  permanent; the catalog is a rebuildable cache that gets re-synced and loses
  rows. A cascade would delete conversations because a dataset was withdrawn.
- **`search_vec` and `doc_len` are Postgres GENERATED columns**, so they cannot
  drift from `search_doc`. The text config is baked into them, which is why
  changing it takes a migration.
- **`document_id` and `resource_uuid` are stripped from the search text** but
  kept in `fields`. data.gov.in adds them to ~98% of datasets; left in, the
  word "document" appeared in 98% of the corpus and a query containing it
  turned an index lookup into a full table scan.
- **A rejected plan is not retried** and a hopeless question costs no LLM call.
  Both are budget decisions, and both are switchable.
- **Redis is never required.** Every cache operation returns a miss on failure;
  the rate limiter falls back to an in-process window.

## Not built

Streaming (FR15), authentication beyond a tester name, and deployment to AWS.
The PRD's vector search (FR2) was deliberately replaced by BM25 — the whole
deterministic-first premise of the project.
