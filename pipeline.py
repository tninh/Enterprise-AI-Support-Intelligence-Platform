"""
app/ingestion/pipeline.py
Document ingestion pipeline: parse → chunk → embed → store.

Designed to run as a Celery task (see tasks.py) so ingestion is
fully async and non-blocking to the API caller.

Flow:
  1. Parse raw bytes into plain text (PDF, DOCX, TXT, MD)
  2. Split into overlapping chunks with tiktoken-aware sizing
  3. Batch-embed chunks via OpenAI text-embedding-3-small
  4. Persist chunks + embeddings to PostgreSQL via pgvector
  5. Update document status throughout
"""
import io
import uuid
from dataclasses import dataclass

import tiktoken
from langchain.text_splitter import RecursiveCharacterTextSplitter
from openai import AsyncOpenAI
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.core.settings import settings
from app.models.document import Chunk, Document, DocumentStatus

log = get_logger(__name__)

# Reuse tokenizer across calls — expensive to initialise
_tokenizer = tiktoken.encoding_for_model("gpt-4o")


# ── Parsers ──────────────────────────────────────────────────────────────────

def _parse_pdf(data: bytes) -> str:
    """Extract text from PDF. Falls back gracefully on encrypted/scanned pages."""
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:
            log.warning("pdf_page_extract_failed", page=i, error=str(exc))
    return "\n\n".join(p for p in pages if p.strip())


def _parse_docx(data: bytes) -> str:
    from docx import Document as DocxDocument
    doc = DocxDocument(io.BytesIO(data))
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _parse_text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


PARSERS = {
    "application/pdf": _parse_pdf,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": _parse_docx,
    "text/plain": _parse_text,
    "text/markdown": _parse_text,
}


def extract_text(data: bytes, mime_type: str) -> str:
    parser = PARSERS.get(mime_type)
    if not parser:
        raise ValueError(f"Unsupported mime type: {mime_type}")
    return parser(data)


# ── Chunking ─────────────────────────────────────────────────────────────────

@dataclass
class TextChunk:
    content: str
    chunk_index: int
    token_count: int
    metadata: dict


def chunk_text(text: str, doc_metadata: dict | None = None) -> list[TextChunk]:
    """
    Split text using LangChain's RecursiveCharacterTextSplitter.
    Uses token counts (tiktoken) rather than character counts for
    accurate context window management downstream.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
        length_function=lambda t: len(_tokenizer.encode(t)),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_text(text)
    return [
        TextChunk(
            content=chunk,
            chunk_index=i,
            token_count=len(_tokenizer.encode(chunk)),
            metadata=doc_metadata or {},
        )
        for i, chunk in enumerate(raw_chunks)
        if chunk.strip()
    ]


# ── Embedding ─────────────────────────────────────────────────────────────────

async def embed_chunks(
    chunks: list[TextChunk],
    client: AsyncOpenAI,
    batch_size: int = 100,
) -> list[list[float]]:
    """
    Batch embed chunks. OpenAI allows up to 2048 inputs per call;
    we use 100 as a conservative default to stay well within rate limits.
    Returns embeddings in the same order as input chunks.
    """
    all_embeddings: list[list[float]] = []
    texts = [c.content for c in chunks]

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        log.debug("embedding_batch", start=i, size=len(batch))
        response = await client.embeddings.create(
            model=settings.openai_embedding_model,
            input=batch,
            dimensions=settings.embedding_dimensions,
        )
        # Response order is guaranteed to match input order
        all_embeddings.extend(e.embedding for e in response.data)

    return all_embeddings


# ── Main pipeline ─────────────────────────────────────────────────────────────

async def run_ingestion_pipeline(
    document_id: uuid.UUID,
    file_data: bytes,
    db: AsyncSession,
    openai_client: AsyncOpenAI,
) -> None:
    """
    Full ingestion pipeline for one document.
    Updates document.status at each stage for visibility.
    Designed to be called from a Celery task.
    """
    # 1. Load document record
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        log.error("document_not_found", document_id=str(document_id))
        return

    async def set_status(status: DocumentStatus) -> None:
        await db.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(status=status)
        )
        await db.commit()
        log.info("document_status_updated", document_id=str(document_id), status=status)

    try:
        await set_status(DocumentStatus.PROCESSING)

        # 2. Parse
        log.info("ingestion_parsing", document_id=str(document_id), mime=doc.mime_type)
        text = extract_text(file_data, doc.mime_type)
        if not text.strip():
            raise ValueError("Document produced no extractable text")

        # 3. Chunk
        chunks = chunk_text(text, doc_metadata={"document_id": str(document_id)})
        log.info("ingestion_chunked", document_id=str(document_id), chunk_count=len(chunks))

        # 4. Embed
        embeddings = await embed_chunks(chunks, openai_client)

        # 5. Persist chunks
        db_chunks = [
            Chunk(
                document_id=document_id,
                chunk_index=c.chunk_index,
                content=c.content,
                embedding=embeddings[i],
                token_count=c.token_count,
                metadata_=c.metadata,
            )
            for i, c in enumerate(chunks)
        ]
        db.add_all(db_chunks)
        await db.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(status=DocumentStatus.READY, chunk_count=len(db_chunks))
        )
        await db.commit()
        log.info(
            "ingestion_complete",
            document_id=str(document_id),
            chunks=len(db_chunks),
        )

    except Exception as exc:
        await set_status(DocumentStatus.FAILED)
        log.error(
            "ingestion_failed",
            document_id=str(document_id),
            error=str(exc),
            exc_info=True,
        )
        raise
