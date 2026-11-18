"""Application settings, read from the environment (and a local .env file)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://datagov:datagov@localhost:5433/datagov"

    # data.gov.in. The /lists catalog endpoint does not require a key;
    # /resource/{resource_id} does.
    datagov_api_key: str | None = None
    ogd_lists_base_url: str = "https://api.data.gov.in/lists"
    ogd_lists_page_size: int = 1000
    ogd_timeout_seconds: float = 30.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
