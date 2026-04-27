# Enterprise AI Support Intelligence Platform

**Sprint 1 — Foundation & RAG Core**

A production-grade RAG system that ingests enterprise knowledge base documents and answers IT support queries with streaming LLM responses, full source attribution, and prompt versioning.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  FastAPI (async)                                             │
│  POST /documents  →  Celery task  →  Ingestion pipeline     │
│  POST /chat/sessions/{id}/messages  →  RAG chain  →  SSE    │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┴──────────────┐
        │                             │
   PostgreSQL + pgvector           Redis
   (documents, chunks,          (Celery broker
    chat history)                + result backend)
```

**Ingestion pipeline** (async, Celery):
`upload → parse (PDF/DOCX/TXT/MD) → chunk (512 tok, 64 overlap) → embed (text-embedding-3-small) → store (pgvector)`

**RAG chain** (per request, streaming):
`embed query → cosine search (ivfflat) → build context → prompt v1.0.0 → stream GPT-4o → SSE to client`

---

## Quickstart

```bash
# 1. Clone and set up environment
cp .env.example .env
# Edit .env — set OPENAI_API_KEY

# 2. Start all services
docker compose up --build

# 3. API is live at http://localhost:8000
# Docs at http://localhost:8000/docs (development mode)
# Celery Flower at http://localhost:5555
```

### Upload a document

```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -F "file=@your_runbook.pdf"
# Returns {"id": "...", "status": "pending"}
# Poll GET /api/v1/documents/{id} until status == "ready"
```

### Chat with the knowledge base

```bash
# Create a session
SESSION=$(curl -s -X POST http://localhost:8000/api/v1/chat/sessions \
  -H "Content-Type: application/json" \
  -d '{"title": "My session"}' | jq -r .id)

# Send a message and stream the response
curl -N -X POST http://localhost:8000/api/v1/chat/sessions/$SESSION/messages \
  -H "Content-Type: application/json" \
  -d '{"content": "How do I reset a user password?"}'
```

SSE response format:
```
data: {"type": "token", "content": "To "}
data: {"type": "token", "content": "reset "}
...
data: {"type": "done", "prompt_version": "support_rag_v1@v1.0.0", "sources": [...]}
data: [DONE]
```

---

## Development

```bash
# Install dependencies
pip install poetry && poetry install

# Run tests
pytest tests/ --cov=app -v

# Lint
ruff check . && ruff format --check .

# Run migrations manually
alembic upgrade head

# Start API (without Docker)
uvicorn app.main:app --reload

# Start worker (without Docker)
celery -A app.ingestion.tasks worker --loglevel=info --queues=ingestion
```

---

## Sprint 1 deliverables

- [x] FastAPI app with lifespan, CORS, request ID middleware, Prometheus metrics
- [x] Async SQLAlchemy + PostgreSQL + pgvector (ivfflat index)
- [x] Alembic migration: documents, chunks, chat_sessions, chat_messages
- [x] Document ingestion: PDF, DOCX, TXT, MD → chunks → embeddings → pgvector
- [x] Celery + Redis for async ingestion (non-blocking API)
- [x] RAG chain: cosine retrieval → context assembly → streaming GPT-4o
- [x] Prompt versioning (every message records `prompt_version`)
- [x] SSE streaming chat endpoint with source attribution
- [x] Structured JSON logging (structlog)
- [x] Unit tests: chunking, parsing, context formatting
- [x] Integration tests: document upload, session CRUD, 404 handling
- [x] Docker Compose: postgres, redis, api, worker, flower
- [x] Multi-stage Dockerfile with non-root user
- [x] GitHub Actions CI: lint → test → build → push to ECR

## Sprint 2 preview

- Multi-provider LLM router with circuit breaker (from this session)
- Prompt registry in DB with A/B versioning
- Cost tracking dashboard
- ServiceNow Table API connector
