from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks_created: int
    message: str


class Source(BaseModel):
    content: str
    source: str
    page: Optional[int] = None
    score: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: Optional[int] = Field(default=5, ge=1, le=20)
    collection: Optional[str] = "documents"


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[Source]
    model: str
    processing_time_ms: float


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    created_at: str


class CollectionStats(BaseModel):
    collection_name: str
    document_count: int
    total_chunks: int
