from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import chat, documents
from app.db.models import Base
from app.db.session import get_engine


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    Base.metadata.create_all(get_engine())
    yield


app = FastAPI(title="RAG + Interview Booking API", lifespan=lifespan)
app.include_router(documents.router)
app.include_router(chat.router)
