from fastapi import APIRouter, HTTPException
from app.models import QueryRequest, QueryResponse
from app.rag.pipeline import RAGPipeline
import logging

logger = logging.getLogger(__name__)
router = APIRouter()
pipeline = RAGPipeline()


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    try:
        result = pipeline.query(
            question=request.question,
            top_k=request.top_k,
        )
        return result
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")
