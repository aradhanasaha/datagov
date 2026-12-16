"""Application settings, read from the environment (and a local .env file)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

# What the Responses API accepts for `reasoning.effort`. Kept here so a value
# that the model would reject fails a test rather than every request.
REASONING_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh"})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://datagov:datagov@localhost:5433/datagov"

    # A SEPARATE database for tests, so integration runs never write to the
    # real catalog. Same container, different database - no extra service.
    test_database_url: str = "postgresql+asyncpg://datagov:datagov@localhost:5433/datagov_test"

    # data.gov.in. The /lists catalog endpoint does not require a key;
    # /resource/{resource_id} does.
    datagov_api_key: str | None = None
    ogd_lists_base_url: str = "https://api.data.gov.in/lists"
    ogd_lists_page_size: int = 500
    ogd_timeout_seconds: float = 30.0

    # --- OpenAI -----------------------------------------------------------
    openai_api_key: str | None = None

    # NEVER hard-code the chat model: the PRD picks it by running the eval set.
    # Default is the smallest family available. Measured on a trivial prompt:
    #   gpt-5-nano  default reasoning -> 215 output tokens (192 of them hidden)
    #   gpt-5-nano  reasoning=minimal ->  23 output tokens
    #   gpt-4o-mini                   ->  11 output tokens
    # Reasoning tokens are billed and invisible, so effort defaults to minimal.
    # gpt-5-nano was DEPRECATED and started returning 404 mid-project, which
    # is precisely why the PRD says never hard-code the model. Changing it is
    # one line here plus an eval re-run.
    openai_chat_model: str = "gpt-5.4-nano"
    # Reasoning effort is set PER TASK, because the two calls differ in kind.
    #
    # The planner chooses a dataset, binds columns and judges whether a
    # follow-up continues the previous turn. Measured on one flaky follow-up,
    # 4 runs each: minimal gave 2 correct, 1 hedge, 1 malformed; low gave 4
    # correct. The cost is ~99 -> ~553 output tokens per call.
    #
    # The answerer copies already-rounded figures into prose. It needs none.
    #
    # These are MODEL-SPECIFIC vocabulary, which is how `minimal` survived the
    # swap from gpt-5-nano to gpt-5.4-nano and broke every answer in the app
    # while the eval reported healthy numbers: `minimal` is not a value the
    # new model accepts, the planner's `low` is, and `--stage plan` never
    # calls the answerer. See REASONING_EFFORTS below.
    planner_reasoning_effort: str = "low"
    answerer_reasoning_effort: str = "none"
    openai_timeout_seconds: float = 60.0

    # The PRD's cap. Estimated from characters, not tokenised, so it is
    # deliberately conservative: a prompt near the limit is refused rather
    # than silently costing more than expected.
    llm_max_input_tokens: int = 6_000

    # How much of the catalog goes into a planner prompt.
    # Raised from 5 after the eval showed five of twenty failures had the
    # right dataset MATCHED but ranked 6, 8, 9, 17 or 22 - outside the window
    # the planner was shown. Ten catches three of those five. Cost: ~2,400
    # tokens of prompt at 5 candidates, ~4,000 at 10, and 25 would breach the
    # 6,000 cap.
    planner_max_candidates: int = 10
    planner_max_columns: int = 25

    # Both default OFF: each doubles the spend per turn.
    planner_retry_on_invalid: bool = False

    # --- the chat orchestration layer (COL) -------------------------------
    # One query rewrite when deterministic retrieval failed. OFF by default,
    # and deliberately so: measured on both eval sets it would fire on 0 of 40
    # questions at `empty`, because retrieval almost never returns nothing -
    # it returns one irrelevant dataset and calls that answerable. Its value
    # is on questions typed by people who do not know the catalog's
    # vocabulary, and those are not in set A (dataset-derived, so it echoes
    # the catalog's words) or set T (terse rephrasings of set A).
    col_enabled: bool = False

    # WHICH VERDICT FIRES IT. "empty" means retrieval genuinely returned
    # nothing usable. "weak" also fires when terms were given up and almost
    # nothing matched - which catches 3 more misses but ALSO fires on 8
    # searches that already found the right dataset, where a rewrite scoring
    # better on level and coverage would replace a correct result with a
    # wrong one. See app/search/assess.py for the measurement.
    col_fire_on: str = "empty"

    # Vocabulary mapping is recall over reasoning: the work is "what would a
    # government department call this", not multi-step inference.
    col_reasoning_effort: str = "low"

    # --- Redis ------------------------------------------------------------
    # Cache only. The PRD is explicit that the app keeps working without it,
    # so every call degrades to a warning rather than an error.
    redis_url: str = "redis://localhost:6380/0"
    cache_ttl_seconds: int = 86_400
    # Responses larger than this are fetched but not cached: one enormous
    # dataset should not evict everything else under allkeys-lru.
    cache_max_bytes: int = 2_000_000
    cache_enabled: bool = True

    # --- API --------------------------------------------------------------
    # The PRD's numbers.
    max_question_chars: int = 1_000
    rate_limit_per_minute: int = 20
    # CORS: the app serves its own minimal page, so same-origin only. Add an
    # origin here deliberately rather than widening to "*".
    cors_allow_origins: list[str] = []


@lru_cache
def get_settings() -> Settings:
    return Settings()
