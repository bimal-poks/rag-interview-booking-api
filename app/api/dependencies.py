from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from qdrant_client import QdrantClient
from redis import Redis
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_session
from app.services.embeddings import Embedder, FastEmbedEmbedder
from app.services.llm import LLM, OpenAICompatibleLLM
from app.services.memory import ChatMemory
from app.services.vector_store import QdrantStore


@lru_cache
def get_embedder() -> Embedder:
    return FastEmbedEmbedder(get_settings().embedding_model)


@lru_cache
def get_store() -> QdrantStore:
    s = get_settings()
    return QdrantStore(QdrantClient(url=s.qdrant_url), s.qdrant_collection, s.embedding_dim)


@lru_cache
def get_llm() -> LLM:
    s = get_settings()
    return OpenAICompatibleLLM(s.llm_api_key, s.llm_base_url, s.llm_model)


@lru_cache
def get_memory() -> ChatMemory:
    s = get_settings()
    client = Redis.from_url(s.redis_url, decode_responses=True)
    return ChatMemory(client, s.history_limit, s.session_ttl_seconds)


SettingsDep = Annotated[Settings, Depends(get_settings)]
SessionDep = Annotated[Session, Depends(get_session)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
StoreDep = Annotated[QdrantStore, Depends(get_store)]
LLMDep = Annotated[LLM, Depends(get_llm)]
MemoryDep = Annotated[ChatMemory, Depends(get_memory)]
