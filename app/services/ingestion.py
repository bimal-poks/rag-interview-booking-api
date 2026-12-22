import uuid

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import Document
from app.schemas import ChunkingStrategy, IngestResponse
from app.services.chunking import chunk_text
from app.services.embeddings import Embedder
from app.services.extraction import extract_text
from app.services.vector_store import QdrantStore


def ingest_document(
    filename: str,
    data: bytes,
    strategy: ChunkingStrategy,
    embedder: Embedder,
    store: QdrantStore,
    db: Session,
    settings: Settings,
) -> IngestResponse:
    text = extract_text(filename, data)
    chunks = chunk_text(text, strategy, settings.chunk_size, settings.chunk_overlap)
    vectors = embedder.embed_documents(chunks)
    document_id = str(uuid.uuid4())
    try:
        store.add(document_id, filename, chunks, vectors)
        db.add(
            Document(
                id=document_id,
                filename=filename,
                chunking_strategy=strategy.value,
                chunk_count=len(chunks),
                size_bytes=len(data),
            )
        )
        db.commit()
    except Exception:
        db.rollback()
        store.delete(document_id)  # avoid vectors without metadata
        raise
    return IngestResponse(
        document_id=document_id,
        filename=filename,
        chunking_strategy=strategy,
        chunk_count=len(chunks),
    )
