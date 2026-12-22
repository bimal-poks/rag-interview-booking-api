from collections.abc import Iterator
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api.dependencies import get_embedder, get_llm, get_memory, get_store
from app.db.models import Base
from app.db.session import get_session
from app.main import app
from app.schemas import ChunkingStrategy
from app.services.chunking import chunk_text
from app.services.llm import LLMReply
from app.services.memory import ChatMemory
from app.services.vector_store import QdrantStore

BOOKING = {"name": "Test User", "email": "test@example.com", "date": "2099-01-05", "time": "10:30"}


class FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class FakeLLM:
    def complete(
        self, messages: list[dict[str, str]], tools: list[dict[str, Any]] | None = None
    ) -> LLMReply:
        if tools and "book" in messages[-1]["content"]:
            return LLMReply("", dict(BOOKING))
        return LLMReply("answer")


@pytest.fixture
def client() -> Iterator[TestClient]:
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)

    def session() -> Iterator[Session]:
        with Session(engine) as db:
            yield db

    store = QdrantStore(QdrantClient(":memory:"), "test", 3)
    memory = ChatMemory(fakeredis.FakeRedis(decode_responses=True), 4, 60)
    app.dependency_overrides = {
        get_session: session,
        get_store: lambda: store,
        get_memory: lambda: memory,
        get_embedder: FakeEmbedder,
        get_llm: FakeLLM,
    }
    yield TestClient(app)
    app.dependency_overrides = {}


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_chunks_respect_size(strategy: ChunkingStrategy) -> None:
    chunks = chunk_text("One sentence here. " * 50 + "x" * 300, strategy, 100, 20)
    assert chunks and all(len(c) <= 100 for c in chunks)


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_ingest_then_chat(client: TestClient, strategy: ChunkingStrategy) -> None:
    upload = client.post(
        "/documents",
        files={"file": ("a.txt", b"Palm trees grow.", "text/plain")},
        data={"strategy": strategy.value},
    )
    assert upload.status_code == 201, upload.text
    for message in ("What grows?", "Why do they?"):
        reply = client.post("/chat", json={"session_id": "s1", "message": message})
        assert reply.json()["sources"][0]["filename"] == "a.txt"


def test_rejects_unsupported_file(client: TestClient) -> None:
    reply = client.post("/documents", files={"file": ("a.docx", b"x")})
    assert reply.status_code == 400


def test_booking_is_stored_once(client: TestClient) -> None:
    body = {"session_id": "s2", "message": "book it"}
    assert client.post("/chat", json=body).json()["booking"]["email"] == BOOKING["email"]
    assert client.post("/chat", json=body).json()["booking"] is None
