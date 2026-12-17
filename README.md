# datagov-chat

[![CI](https://github.com/aradhanasaha/datagov/actions/workflows/ci.yml/badge.svg)](https://github.com/aradhanasaha/datagov/actions/workflows/ci.yml)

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
   │     └─ 1b. COL  rewrite the words, ONLY if search failed  LLM call 0*
   ├─ 2. PLAN        choose a dataset, bind real columns       LLM call 1
   ├─ 3. FETCH       data.gov.in, schema-validated first       no model
   ├─ 4. COMPUTE     pandas: sum / mean / min / max / count    no model
   └─ 5. ANSWER      write prose from the computed result      LLM call 2
```

`*` off by default, and never on a search that worked.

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

When too little matches, terms are dropped **least-informative first**. Which
term that is takes **two** signals, because document frequency alone gets it
badly wrong. df says how rare a word is across 162,243 datasets; it cannot say
whether the word has anything to do with the rest of the question:

```
"i want to know about delhi pollution data"
  word        df        co-occurs with      df says        support says
  know         6        nothing             most informative   filler
  want        19        nothing             informative        filler
  pollution  853        delhi (32)          drop it            topic
  delhi    3,839        pollution (32)      drop it first      topic
```

Relaxation duly gave up both topic words and searched the catalog for
`want & know`. The second signal is **co-occurrence support**: how many
datasets a term shares with some other term of the same question. A term below
the threshold sorts last and is given up first, so the question now retrieves
*Location wise daily Ambient Air Quality of Delhi* instead of the
*Know India Programme*.

Support is a **gate, not a ranking**. Above the threshold every term is equal
and df decides. Grading by support was measured and is wrong: on
`so2 chhattisgarh 2013` the pollutant has support 27 against the state's 105,
so ordering by it would give up the pollutant and keep the state.

The probe costs one round trip, with `LIMIT 2` inside it — the rule only asks
whether a term co-occurs *at all*, so counting past the threshold is work whose
answer is never read. Median 6 ms, 85 ms on a nine-term question, and **+19 ms
on median retrieval end to end**.

There is a floor on top of all this: at least two matched terms, whatever the
question's length. Below it the system returns "no dataset fits" with the
closest matches and **spends nothing** — no LLM call is made at all.

That floor exists because one term is not enough signal. `compare` appears in
1 of 162,243 datasets, so relaxing to a single term once made
*"how does that compare with Karnataka?"* retrieve a health-indicators dataset
that happened to contain the word.

Ranking is BM25 computed in Python over the candidate set, using **global**
document frequencies from a `term_df` table — IDF is corpus-wide and cannot be
derived from a subset. A human confirmation adds a logarithmic boost that can
nudge the order but never swamp relevance.

---

## The fallback layer, and how it is stopped from taking over

Deterministic retrieval has one failure it cannot fix by itself: the asker's
everyday word is not the catalog's official word. `pollution` is indexed as
`ambient air quality`; `chcs` as `community health centres`. No amount of
BM25 tuning bridges that, because the word simply is not in the index.

So there is one LLM call for it — the chat orchestration layer — and it runs
**only on queries deterministic search could not answer**. Six constraints
keep it from becoming the thing that decides which dataset wins:

| | constraint | what it prevents |
|---|---|---|
| 1 | **It runs second** | a hopeless question costs nothing; the happy path makes no extra call |
| 2 | **It emits terms, not results** | it cannot rank, pick a resource id or set a filter — the rewritten words go back through the same `search()` |
| 3 | **Its vocabulary is validated against the index** | it cannot invent words; every term is checked against `term_df` first |
| 4 | **One attempt, no loop** | cost is bounded at exactly +1 call on the failure path |
| 5 | **It must win on the deterministic scoreboard** | a rewrite that scores worse on relaxation level and coverage is discarded |
| 6 | **It says what it substituted** | the answer is about the words that were *used*, and the UI shows both lists |

Constraint 3 is the load-bearing one. The model proposes freely from world
knowledge, and then every word it proposed is resolved through the same
`to_tsvector` the documents were indexed with and kept only if the corpus
actually contains it. The model is not generating a query; it is **mapping
onto a fixed lexicon of 44,482 terms**. That is the difference between
assisting retrieval and replacing it.

Constraint 5 is the one that makes it safe to be wrong. "Better" is judged by
the scoring that was already there — candidates beat none, clearing the
coverage floor beats not clearing it, a lower relaxation level beats a higher
one. Total matches is deliberately *not* a tiebreaker, because a rewrite that
matches more datasets has usually got broader rather than better.

### It is off by default, and the reason is a measurement

Classifying every retrieval miss across both eval sets (40 questions, 9
misses):

```
RANKING    6   right dataset retrieved, shown at rank 11-40
JUNK       3   subject dropped by relaxation
VOCAB      0   no word the catalog lacks
```

Zero. The COL's one job does not appear in either eval set — and it cannot,
because set A was written *from* datasets (so it echoes their vocabulary) and
set T is terse rephrasings of set A. On those 40 questions the fallback fires
0 times.

It fires on questions people actually type. From a real session:

```
"i want to know about delhi pollution data"
   terms   : want know delhi pollution
   used    : know            <- 'want' is in 274 datasets, 'pollution' in far more
   dropped : want pollution delhi
   top     : Country-wise Number of Participants in the Know India Programme
```

With the COL on, the same question rewrites to `ambient air quality, so2,
no2, rspm, delhi`, lands on *Location wise daily Ambient Air Quality of
Delhi*, and answers from 704 rows. And `what is the price of bitcoin` is
declined — `rewritable: false`, no second search, 858 input tokens spent
saying so and reported rather than dropped.

### What it still cannot do

Six of the nine current misses are **ranking** failures: the words already
match at relaxation level 0 and the right dataset sits at rank 11 to 40,
below the ten that are shown. A rewrite could only move those by guessing
words from the target's title, which is the model selecting a dataset under
another name — exactly what constraint 2 forbids. Those need scoring work,
not vocabulary work.

And the trigger has a known blind spot. `assess()` is built from relaxation
level, surviving terms, total matches and the top candidate's matched terms —
all of which derive from document frequency. Document frequency is also what
is broken: `want` appears in 274 of 162,243 datasets and `electricity` in
5,750, so relaxation keeps `want`, drops `electricity`, and then reports that
it kept the informative word. Two eval questions make the point exactly:

```
A12  hit=True   n=6 dropped=4 level=4 matches=1 top=6
A15  hit=False  n=6 dropped=4 level=4 matches=1 top=6
```

Identical on every signal retrieval produces, opposite outcomes. No threshold
separates them. Nine candidate rules were tried; the best reached 50%
precision. The shipped rule (`dropped >= 3 and matches <= 2`) fires four times
across both sets - twice on a real miss, and twice on a search that had
already found the right dataset:

```
empty (fires by default) :  0  (none)
weak, already correct    :  2  A12 A13
weak, actually a miss    :  2  A10 A15
```

That is why `weak` is computed but not acted on by default. A coin flip would
be tolerable if the downside were only a wasted call, but it is not:
constraint 5 keeps whichever result scores better, so a broader rewrite can
replace the correct answer on A12 or A13.

The signal that *would* discriminate is co-occurrence support — `AND(want,
delhi)` matches 0 datasets while `AND(pollut, delhi)` matches 32. It is
deterministic, it is not document frequency, and it would fix the relaxation
ordering as well as the detection. That is the next piece of retrieval work,
and it is a precondition for turning the `weak` trigger on.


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
| expected dataset offered | 45% | **85%** | — |
| planner then chose it | 20% | **60%** | 80% |
| plan validity | 45% | **95%** | 95% ✓ |
| filters correct | 60% | **100%** | — |
| latency p95 | 12.8 s | **5.5 s** | 6 s ✓ |

**Dataset accuracy still misses its target.** Of the eight remaining failures,
three are ranking — the right dataset is in the candidate pool at rank 11 to
40, below the ten the planner is shown — and five are questions where the
planner was shown the right dataset and chose a different one.

Everything in that table was measured by the runner in this repo, and every
change above was measured before and after.

### What was actually wrong with retrieval

Worth recording, because none of it was what the symptom suggested. Retrieval
sat at 55% and the failures looked like a ranking problem. Asking a different
question — not "why did the wrong dataset win?" but "which of the user's words
does the *right* dataset not contain?" — found four bugs, three of them silent:

**A query asked for words the index does not store.** `_resolve_terms` turns
"subdivision" into the lexeme `subdivis`, the token actually in `search_vec`.
Feeding that back through `to_tsquery('english', …)` stemmed it a second time,
to `subdivi`, which no document holds. Stemming is not idempotent, so the whole
class of words whose stem still ends in `-s` was unfindable — **38.6% of the
catalog's 48,283 indexed terms could not be matched by any query at all.** A
hyphenated lexeme failed differently: `crop-wis` re-parses to a *phrase* query
demanding three tokens at consecutive positions. Both were silent because
`term_df` is built from the documents, so IDF kept reporting a healthy
frequency for words the index could not find. Lexemes now go back verbatim.

**A slash joins words into one token.** Postgres classifies `RSPM/PM10` as a
file path and emits one lexeme, so neither "rspm" nor "pm10" matches it —
and 31.2% of the catalog has a slash in its searchable text. `State/UT-wise`
is one of its commonest title prefixes, so `state` could not match the datasets
most likely to be about states.

**A year was treated as a word.** "Sub Divisional Monthly Rainfall from 1901 to
2017" does not contain the token `1950`; it states a range. Requiring the year
excluded exactly the datasets with the widest coverage. Dropping it outright
was equally wrong — 20% of the catalog is year-variant families where the year
is the only discriminator. The year is now tried first and given up first, and
`YearRange.covers()` ranks datasets that cover the asked year above those
silent about it, and those above any covering a different period.

**IDF misjudges prepositions.** Document frequency is measured over dataset
titles, so for `across` it answers the wrong question: 274 of 162,243 datasets,
rating it *more* informative than `electricity` (5,750) — rare not because it
is distinctive but because nobody titles a dataset "across". Relaxation drops
the commonest term first, so "electricity price per unit across states" relaxed
to `across & price`.

**And a filler list cannot fix that in general.** `across` was handled by
adding it to a stop list; `want`, `know` and `specific` were not on it, and no
list written in advance ever covers the next word. The structural answer is
co-occurrence support, above — the one signal in this system **not** derived
from document frequency. It was measured against all forty eval questions plus
five real typed ones before being shipped:

```
flagged as filler   want (0), know (0), specific (1), 1950 (0)
false positives     0 of 40 eval questions
eval result         identical before and after — byte for byte
fixed               "i want to know about delhi pollution data"
still broken        "how many people died of covid in kerala"
```

That last line is the honest limit. Support is pairwise, so `died` and `people`
prop each other up at 8 and 5, both survive, and df then drops `covid` and
`kerala` for being commoner. A fixed-point pass would close it.

The threshold is 2, and it is pinned from both sides rather than tuned:
`specific` has support 1 and must go, `kerala` has support 2 and must stay.
One dataset either way and the rule would need rethinking, not retuning.

Two things about relaxation changed with them. A relaxed term had stopped being
*scored* as well as required, so dropping `illiterate` left the one dataset
about the education background of juveniles indistinguishable from 132 merely
about juveniles, at rank 126; a relaxed term now stops being **required** but
keeps being **rewarded**. And relaxation only ran when a level matched
*nothing*, so one coincidental match on a six-term AND ended the search and
handed the planner a single wrong candidate; levels now merge until the list is
full, which is safe only because coverage is the primary sort key.

The test suite was green through all of it. Two tests now assert the invariant
it could not see — that no term in `term_df` is unreachable — and the second one
found the hyphen bug on its first run.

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
| `http://localhost:8000/sandbox` | drive the deterministic engine by hand, no model |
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
pytest                    # 449 tests; 97 integration ones use a separate seeded database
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

---

## License

MIT. See [LICENSE](LICENSE).

The data itself is not mine: datasets come from [data.gov.in](https://data.gov.in)
under its own terms, and every answer cites the resource it was computed from.
