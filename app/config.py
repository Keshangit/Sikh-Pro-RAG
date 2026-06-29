from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str | None = Field(default=None, alias="DATABASE_URL")
    gemini_api_key: str = Field(alias="GEMINI_API_KEY")
    api_key: str = Field(alias="API_KEY")

    gemini_embedding_model: str = Field(default="gemini-embedding-2", alias="GEMINI_EMBEDDING_MODEL")
    gemini_generation_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_GENERATION_MODEL")
    embedding_dimensions: int = Field(default=768, alias="EMBEDDING_DIMENSIONS")

    chunk_size_chars: int = Field(default=1800, alias="CHUNK_SIZE_CHARS")
    chunk_overlap_chars: int = Field(default=250, alias="CHUNK_OVERLAP_CHARS")
    default_top_k: int = Field(default=5, alias="DEFAULT_TOP_K")
    max_top_k: int = Field(default=10, alias="MAX_TOP_K")
    max_upload_bytes: int = Field(default=10_000_000, alias="MAX_UPLOAD_BYTES")
    db_pool_size: int = Field(default=5, alias="DB_POOL_SIZE")


@lru_cache
def get_settings() -> Settings:
    return Settings()
