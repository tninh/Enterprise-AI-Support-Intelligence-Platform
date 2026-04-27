"""
app/rag/retriever.py
Retrieval layer: embed a query, find the nearest chunks via pgvector,
return ranked results with their source document metadata.

Uses cosine similarity (1 - cosine_distance) so scores are in [0, 1].
Chunks below the similarity threshold are filtered out to prevent
the LLM from being confused by weakly-relevant context.
"""
import uuid
from dataclasses import dataclass

from openai import AsyncOpenAI
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.settings import settings
from app.core.logging import get_logger
from app.models.document import Chunk, Document

log = get_logger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    chunk_index: int
    content: str
    similarity: float
    token_count: int


async def embed_query(query: str, client: AsyncOpenAI) -> list[float]:
    response = await client.embeddings.create(
        model=settings.openai_embedding_model,
        input=query,
        dimensions=settings.embedding_dimensions,
    )
    return response.data[0].embedding


async def retrieve(
    query: str,
    db: AsyncSession,
    openai_client: AsyncOpenAI,
    top_k: int | None = None,
    similarity_threshold: float | None = None,
    document_ids: list[uuid.UUID] | None = None,
) -> list[RetrievedChunk]:
    """
    Semantic search over the chunk store.

    Args:
        query: Natural language query string.
        db: Async SQLAlchemy session.
        openai_client: For embedding the query.
        top_k: Number of results to return (defaults to settings.rag_top_k).
        similarity_threshold: Minimum cosine similarity (0–1).
        document_ids: Optional filter to search within specific documents only.

    Returns:
        List of RetrievedChunk sorted by similarity descending.
    """
    k = top_k or settings.rag_top_k
    threshold = similarity_threshold or settings.rag_similarity_threshold

    query_embedding = await embed_query(query, openai_client)

    # pgvector cosine distance: <=> operator
    # Convert to similarity: 1 - distance
    # Using raw SQL for the vector operator — SQLAlchemy ORM doesn't
    # natively support pgvector operators yet
    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.chunk_index,
            Chunk.content,
            Chunk.token_count,
            Document.title,
            (1 - Chunk.embedding.cosine_distance(query_embedding)).label("similarity"),
        )
        .join(Document, Chunk.document_id == Document.id)
        .where(
            (1 - Chunk.embedding.cosine_distance(query_embedding)) >= threshold
        )
        .order_by(
            Chunk.embedding.cosine_distance(query_embedding)
        )
        .limit(k)
    )

    if document_ids:
        stmt = stmt.where(Chunk.document_id.in_(document_ids))

    result = await db.execute(stmt)
    rows = result.all()

    log.debug(
        "rag_retrieved",
        query_preview=query[:80],
        results=len(rows),
        top_similarity=round(rows[0].similarity, 3) if rows else None,
    )

    return [
        RetrievedChunk(
            chunk_id=row.id,
            document_id=row.document_id,
            document_title=row.title,
            chunk_index=row.chunk_index,
            content=row.content,
            similarity=round(row.similarity, 4),
            token_count=row.token_count,
        )
        for row in rows
    ]


def format_context(chunks: list[RetrievedChunk], max_tokens: int = 2000) -> str:
    """
    Format retrieved chunks into a context block for the LLM prompt.
    Respects a token budget — stops adding chunks once budget is exceeded.
    Includes source attribution so the LLM can cite its answers.
    """
    lines = []
    token_sum = 0
    for i, chunk in enumerate(chunks):
        if token_sum + chunk.token_count > max_tokens:
            break
        lines.append(
            f"[Source {i+1}: {chunk.document_title}, chunk {chunk.chunk_index}]\n"
            f"{chunk.content}"
        )
        token_sum += chunk.token_count

    return "\n\n---\n\n".join(lines)
