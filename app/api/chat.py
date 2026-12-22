from fastapi import APIRouter

from app.api.dependencies import (
    EmbedderDep,
    LLMDep,
    MemoryDep,
    SessionDep,
    SettingsDep,
    StoreDep,
)
from app.schemas import ChatRequest, ChatResponse
from app.services.rag import RAGService

router = APIRouter(prefix="/chat", tags=["conversational-rag"])


@router.post("", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    llm: LLMDep,
    embedder: EmbedderDep,
    store: StoreDep,
    memory: MemoryDep,
    db: SessionDep,
    settings: SettingsDep,
) -> ChatResponse:
    service = RAGService(llm, embedder, store, memory, db, settings)
    return service.chat(request.session_id, request.message)
