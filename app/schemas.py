import datetime as dt
from enum import StrEnum

from pydantic import BaseModel, EmailStr, Field


class ChunkingStrategy(StrEnum):
    FIXED = "fixed"
    SENTENCE = "sentence"


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunking_strategy: ChunkingStrategy
    chunk_count: int


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)


class BookingDetails(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    date: dt.date
    time: dt.time


class Source(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source] = []
    booking: BookingDetails | None = None
