from fastapi import APIRouter, UploadFile, File, HTTPException
from app.models import DocumentUploadResponse, CollectionStats
from app.rag.pipeline import RAGPipeline
from app.config import settings
import uuid
import os
import tempfile
import logging

logger = logging.getLogger(__name__)
router = APIRouter()
pipeline = RAGPipeline()

os.makedirs(settings.upload_dir, exist_ok=True)

ALLOWED_TYPES = {"application/pdf", "text/plain", "text/markdown"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"File type {file.content_type} not supported. Use PDF or TXT.",
        )

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413, detail="File too large. Maximum size is 10MB."
        )

    document_id = str(uuid.uuid4())

    try:
        if file.content_type == "application/pdf":
            suffix = ".pdf"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            chunks = pipeline.ingest_pdf(tmp_path, document_id, file.filename)
            os.unlink(tmp_path)
        else:
            text_content = content.decode("utf-8")
            chunks = pipeline.ingest_text(text_content, document_id, file.filename)

        return DocumentUploadResponse(
            document_id=document_id,
            filename=file.filename,
            chunks_created=chunks,
            message=f"Successfully ingested '{file.filename}' into {chunks} searchable chunks",
        )
    except Exception as e:
        logger.error(f"Error ingesting document: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to process document: {str(e)}"
        )


@router.get("/stats", response_model=CollectionStats)
async def get_stats():
    stats = pipeline.get_stats()
    return CollectionStats(
        collection_name=stats["collection_name"],
        document_count=0,
        total_chunks=stats["total_chunks"],
    )
