import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self._client = client
        self._collection = collection
        if not client.collection_exists(collection):
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def add(
        self, document_id: str, filename: str, chunks: list[str], vectors: list[list[float]]
    ) -> None:
        points = [
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": index,
                    "text": chunk,
                },
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        self._client.upload_points(self._collection, points, wait=True)

    def delete(self, document_id: str) -> None:
        match = models.FieldCondition(
            key="document_id", match=models.MatchValue(value=document_id)
        )
        self._client.delete(self._collection, models.Filter(must=[match]))

    def search(self, vector: list[float], limit: int) -> list[RetrievedChunk]:
        result = self._client.query_points(self._collection, query=vector, limit=limit)
        return [RetrievedChunk(score=p.score, **(p.payload or {})) for p in result.points]
