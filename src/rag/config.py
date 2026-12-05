"""Application settings, read once from the environment or a ``.env`` file.

Every variable uses the ``RAG_`` prefix, so ``database_url`` comes from
``RAG_DATABASE_URL``. A missing or malformed value fails at startup instead of
deep inside a request.
"""

from pydantic import PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration shared by the CLI, the API, the worker and migrations."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    database_url: PostgresDsn
