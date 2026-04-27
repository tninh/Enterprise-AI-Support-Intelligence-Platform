"""
app/api/routes/documents.py
Document ingestion endpoints.

POST /documents        — upload a file, kick off async ingestion
GET  /documents        — list all documents with status
GET  /documents/{id}   — get a single document + chunk count
DELETE /documents/{id} — delete document and all its chunks
"""
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.settings import settings
from app.core.logging import get_logger
from app.db.engine import get_db
from app.ingestion.tasks import ingest_document
from app.models.document import Document, DocumentStatus

router = APIRouter(prefix="/documents", tags=["documents"])
log = get_logger(__name__)


class DocumentResponse(BaseModel):
    id: uuid.UUID
    title: str
    source_filename: str
    mime_type: str
    status: DocumentStatus
    chunk_count: int

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document for ingestion",
)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    """
    Accept a document upload, create a DB record, queue ingestion as a
    Celery task, and immediately return 202 Accepted.

    Poll GET /documents/{id} to check status (pending → processing → ready).
    """
    # Validate mime type
    if file.content_type not in settings.allowed_mime_types:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type: {file.content_type}. "
                   f"Allowed: {settings.allowed_mime_types}",
        )

    # Validate file size
    data = await file.read()
    if len(data) > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.max_file_size_mb}MB limit",
        )

    doc = Document(
        title=file.filename or "Untitled",
        source_filename=file.filename or "unknown",
        mime_type=file.content_type,
        status=DocumentStatus.PENDING,
    )
    db.add(doc)
    await db.flush()  # get the generated UUID before commit

    log.info("document_upload_accepted", document_id=str(doc.id), filename=file.filename)

    # Queue ingestion — pass file data as hex (JSON-safe)
    ingest_document.delay(str(doc.id), data.hex())

    return DocumentResponse.model_validate(doc)


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    db: AsyncSession = Depends(get_db),
    limit: int = 50,
    offset: int = 0,
) -> DocumentListResponse:
    result = await db.execute(
        select(Document).order_by(Document.created_at.desc()).limit(limit).offset(offset)
    )
    docs = result.scalars().all()
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(d) for d in docs],
        total=len(docs),
    )


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentResponse.model_validate(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> None:
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    await db.delete(doc)  # cascades to chunks
    log.info("document_deleted", document_id=str(document_id))
