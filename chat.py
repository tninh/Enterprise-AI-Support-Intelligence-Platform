"""
app/api/routes/chat.py
Chat endpoints with Server-Sent Events streaming.

POST /chat/sessions               — create a new chat session
GET  /chat/sessions               — list sessions
POST /chat/sessions/{id}/messages — send a message, stream response via SSE
GET  /chat/sessions/{id}/messages — get full message history
"""
import json
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.settings import settings
from app.core.logging import get_logger
from app.db.engine import get_db
from app.models.document import ChatMessage, ChatSession
from app.rag.chain import RAGResult, stream_rag_response

router = APIRouter(prefix="/chat", tags=["chat"])
log = get_logger(__name__)


# ── Dependency: shared OpenAI client ─────────────────────────────────────────

def get_openai_client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class SessionCreate(BaseModel):
    title: str | None = None


class SessionResponse(BaseModel):
    id: uuid.UUID
    title: str | None

    model_config = {"from_attributes": True}


class MessageRequest(BaseModel):
    content: str


class MessageResponse(BaseModel):
    id: uuid.UUID
    role: str
    content: str
    prompt_version: str | None
    retrieved_chunk_ids: list
    token_count: int
    latency_ms: int

    model_config = {"from_attributes": True}


# ── Session endpoints ─────────────────────────────────────────────────────────

@router.post("/sessions", response_model=SessionResponse, status_code=201)
async def create_session(
    body: SessionCreate,
    db: AsyncSession = Depends(get_db),
) -> SessionResponse:
    session = ChatSession(title=body.title)
    db.add(session)
    await db.flush()
    return SessionResponse.model_validate(session)


@router.get("/sessions", response_model=list[SessionResponse])
async def list_sessions(db: AsyncSession = Depends(get_db)) -> list[SessionResponse]:
    result = await db.execute(
        select(ChatSession).order_by(ChatSession.created_at.desc()).limit(50)
    )
    return [SessionResponse.model_validate(s) for s in result.scalars().all()]


# ── Streaming chat endpoint ───────────────────────────────────────────────────

@router.post("/sessions/{session_id}/messages")
async def send_message(
    session_id: uuid.UUID,
    body: MessageRequest,
    db: AsyncSession = Depends(get_db),
    openai_client: AsyncOpenAI = Depends(get_openai_client),
) -> StreamingResponse:
    """
    Send a message and receive a streaming SSE response.

    SSE event format:
      data: {"type": "token", "content": "Hello"}
      data: {"type": "done", "session_id": "...", "prompt_version": "..."}
      data: [DONE]
    """
    # Verify session exists
    result = await db.execute(select(ChatSession).where(ChatSession.id == session_id))
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Load history for context
    history_result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at)
        .limit(20)  # last 20 messages for context window
    )
    history = [
        {"role": m.role, "content": m.content}
        for m in history_result.scalars().all()
    ]

    # Persist user message immediately
    user_msg = ChatMessage(
        session_id=session_id,
        role="user",
        content=body.content,
    )
    db.add(user_msg)
    await db.commit()

    async def event_stream() -> AsyncIterator[str]:
        full_response = []
        rag_result: RAGResult | None = None

        async for item in stream_rag_response(
            query=body.content,
            session_id=session_id,
            db=db,
            openai_client=openai_client,
            history=history,
        ):
            if isinstance(item, RAGResult):
                rag_result = item
            else:
                full_response.append(item)
                payload = json.dumps({"type": "token", "content": item})
                yield f"data: {payload}\n\n"

        # Persist assistant message after stream completes
        if rag_result:
            assistant_msg = ChatMessage(
                session_id=session_id,
                role="assistant",
                content="".join(full_response),
                prompt_version=rag_result.prompt_version,
                retrieved_chunk_ids=[
                    str(c.chunk_id) for c in rag_result.retrieved_chunks
                ],
                token_count=rag_result.total_tokens,
                latency_ms=rag_result.latency_ms,
            )
            db.add(assistant_msg)
            await db.commit()

            done_payload = json.dumps({
                "type": "done",
                "session_id": str(session_id),
                "prompt_version": rag_result.prompt_version,
                "latency_ms": rag_result.latency_ms,
                "sources": [
                    {
                        "document_title": c.document_title,
                        "similarity": c.similarity,
                    }
                    for c in rag_result.retrieved_chunks
                ],
            })
            yield f"data: {done_payload}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )


@router.get("/sessions/{session_id}/messages", response_model=list[MessageResponse])
async def get_messages(
    session_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> list[MessageResponse]:
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at)
    )
    return [MessageResponse.model_validate(m) for m in result.scalars().all()]
