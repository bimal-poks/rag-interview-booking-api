from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.api.dependencies import EmbedderDep, SessionDep, SettingsDep, StoreDep
from app.schemas import ChunkingStrategy, IngestResponse
from app.services.extraction import ExtractionError
from app.services.ingestion import ingest_document

router = APIRouter(prefix="/documents", tags=["ingestion"])


@router.post("", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
def upload_document(
    file: Annotated[UploadFile, File()],
    embedder: EmbedderDep,
    store: StoreDep,
    db: SessionDep,
    settings: SettingsDep,
    strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.SENTENCE,
) -> IngestResponse:
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="File is too large.")
    filename = Path(file.filename or "").name
    try:
        return ingest_document(filename, data, strategy, embedder, store, db, settings)
    except ExtractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
