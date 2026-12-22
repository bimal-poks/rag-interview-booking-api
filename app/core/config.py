from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./app.db"
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"

    llm_api_key: str = ""
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 4
    history_limit: int = 12
    session_ttl_seconds: int = 86_400
    max_upload_bytes: int = 5 * 1024 * 1024
    timezone: str = "Asia/Kathmandu"


@lru_cache
def get_settings() -> Settings:
    return Settings()
