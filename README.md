# RAG + Interview Booking API

FastAPI backend with document ingestion and a custom conversational RAG pipeline (no RetrievalQAChain).

**Stack:** Qdrant (vectors), SQLite via SQLAlchemy (metadata, bookings), Redis (chat memory),
FastEmbed `bge-small-en-v1.5` (embeddings), Groq through the OpenAI-compatible API (LLM).

## Run (Python 3.11+, Docker)

    docker compose up -d
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env        # add your LLM_API_KEY
    uvicorn app.main:app --reload

The first request that needs embeddings downloads the model. API docs: http://localhost:8000/docs

## API

    curl -F "file=@notes.txt" -F "strategy=sentence" http://localhost:8000/documents
    curl -H "Content-Type: application/json" \
      -d '{"session_id":"demo","message":"What is this document about?"}' \
      http://localhost:8000/chat

## Design

- **Chunking:** `fixed` (character window with overlap) or `sentence` (packs whole sentences).
- **Chat flow:** load Redis history, rewrite follow-ups into a standalone query, search Qdrant,
  call the LLM with context, history and a `book_interview` tool.
- **Booking:** tool arguments are validated with Pydantic, past times and duplicates are rejected,
  and the confirmation text is built from the stored data.

## Tests

    pytest

Tests replace the LLM, embedder and Redis with fakes and use in-memory Qdrant and SQLite.

## Limitations

No authentication, OCR or database migrations. Session IDs are supplied by the client.
