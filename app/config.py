from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "local"
    database_url: str = "postgresql+psycopg://postgres:postgres@db:5432/agents"
    worker_poll_interval_ms: int = 500
    sse_poll_interval_ms: int = 250
    code_sandbox_timeout_sec: int = 2
    web_search_top_k: int = 4
    max_tool_retries: int = 2
    default_context_budget: int = 1400
    trace_ui_page_size: int = 200


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

