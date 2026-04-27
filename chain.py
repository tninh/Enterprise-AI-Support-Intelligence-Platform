"""
app/rag/chain.py
The RAG chain: retrieve → build prompt → stream LLM response.

Prompt versioning is baked in from day one — every chat message
stored in the DB includes the prompt_version used to generate it.
This makes debugging regressions trivial: filter chat_messages by
prompt_version to isolate the effect of a prompt change.
"""
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

import tiktoken
from openai import AsyncOpenAI

from app.core.logging import get_logger
from app.core.settings import settings
from app.rag.retriever import RetrievedChunk, format_context, retrieve
from app.db.engine import AsyncSession

log = get_logger(__name__)

_tokenizer = tiktoken.encoding_for_model("gpt-4o")

# ── Prompt registry (inline for Sprint 1, extract to DB in Sprint 2) ─────────

PROMPTS: dict[str, dict] = {
    "support_rag_v1": {
        "version": "v1.0.0",
        "system": (
            "You are an expert IT support assistant. "
            "Answer the user's question using ONLY the provided context. "
            "If the context does not contain enough information to answer confidently, "
            "say so clearly — do not hallucinate. "
            "Always cite the source document name when referencing specific information.\n\n"
            "Context:\n{context}"
        ),
    }
}


def get_prompt(prompt_id: str, **kwargs) -> tuple[str, str]:
    """
    Returns (rendered_system_prompt, version_string).
    Version string goes into every log line and DB record.
    """
    p = PROMPTS[prompt_id]
    rendered = p["system"].format(**kwargs)
    version = f"{prompt_id}@{p['version']}"
    return rendered, version


# ── Context window management ─────────────────────────────────────────────────

def build_messages(
    system_prompt: str,
    history: list[dict],
    user_query: str,
    max_context_tokens: int = 6000,
) -> list[dict]:
    """
    Assemble the messages array for the LLM.
    Trims history from oldest→newest to stay within token budget.
    """
    system_tokens = len(_tokenizer.encode(system_prompt))
    query_tokens = len(_tokenizer.encode(user_query))
    budget = max_context_tokens - system_tokens - query_tokens - 200  # 200 reserve

    kept_history: list[dict] = []
    for msg in reversed(history):
        cost = len(_tokenizer.encode(msg["content"]))
        if budget - cost < 0:
            break
        kept_history.insert(0, msg)
        budget -= cost

    return [
        {"role": "system", "content": system_prompt},
        *kept_history,
        {"role": "user", "content": user_query},
    ]


# ── Streaming RAG chain ───────────────────────────────────────────────────────

@dataclass
class RAGResult:
    """Metadata emitted after the stream completes."""
    session_id: uuid.UUID
    prompt_version: str
    retrieved_chunks: list[RetrievedChunk]
    total_tokens: int
    latency_ms: int


async def stream_rag_response(
    query: str,
    session_id: uuid.UUID,
    db: AsyncSession,
    openai_client: AsyncOpenAI,
    history: list[dict] | None = None,
    prompt_id: str = "support_rag_v1",
) -> AsyncIterator[str | RAGResult]:
    """
    Full RAG pipeline as an async generator.

    Yields:
      - str tokens as they stream from the LLM
      - A final RAGResult object (not str) with metadata

    Callers should check `isinstance(item, RAGResult)` to detect the
    final metadata item and handle it separately (e.g. persist to DB).

    Usage:
        async for item in stream_rag_response(...):
            if isinstance(item, RAGResult):
                await persist_message(item)
            else:
                await websocket.send_text(item)
    """
    start_ms = int(time.monotonic() * 1000)

    # 1. Retrieve relevant chunks
    chunks = await retrieve(query, db, openai_client)
    context = format_context(chunks, max_tokens=2000)

    if not chunks:
        log.warning("rag_no_results", query_preview=query[:80])

    # 2. Build prompt
    system_prompt, prompt_version = get_prompt(prompt_id, context=context)
    messages = build_messages(
        system_prompt=system_prompt,
        history=history or [],
        user_query=query,
    )

    log.info(
        "rag_chain_dispatch",
        session_id=str(session_id),
        prompt_version=prompt_version,
        chunk_count=len(chunks),
        message_count=len(messages),
    )

    # 3. Stream LLM response
    total_tokens = 0
    async with openai_client.beta.chat.completions.stream(
        model=settings.openai_model,
        messages=messages,
        temperature=0.1,    # low temp for support use case — we want consistency
        max_tokens=1024,
    ) as stream:
        async for event in stream:
            if event.type == "content.delta":
                yield event.delta
            elif event.type == "usage":
                total_tokens = event.usage.total_tokens

    latency_ms = int(time.monotonic() * 1000) - start_ms

    log.info(
        "rag_chain_complete",
        session_id=str(session_id),
        latency_ms=latency_ms,
        total_tokens=total_tokens,
        prompt_version=prompt_version,
    )

    # 4. Yield metadata as final item
    yield RAGResult(
        session_id=session_id,
        prompt_version=prompt_version,
        retrieved_chunks=chunks,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
    )
