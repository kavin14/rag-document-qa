import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from typing import List, Tuple
from app.config import settings
from app.rag.embeddings import get_embeddings
import logging
import os

logger = logging.getLogger(__name__)


class VectorStoreRetriever:
    def __init__(self, collection_name: str = None):
        self.collection_name = collection_name or settings.collection_name
        self.embeddings = get_embeddings()
        os.makedirs(settings.chroma_persist_dir, exist_ok=True)
        self._vectorstore = None

    @property
    def vectorstore(self) -> Chroma:
        if self._vectorstore is None:
            self._vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=settings.chroma_persist_dir,
            )
        return self._vectorstore

    def add_documents(self, documents: List[Document]) -> List[str]:
        ids = self.vectorstore.add_documents(documents)
        logger.info(f"Added {len(documents)} chunks to collection '{self.collection_name}'")
        return ids

    def similarity_search_with_score(
        self, query: str, k: int = 5
    ) -> List[Tuple[Document, float]]:
        results = self.vectorstore.similarity_search_with_relevance_scores(query, k=k)
        return results

    def get_collection_stats(self) -> dict:
        collection = self.vectorstore._collection
        count = collection.count()
        return {"collection_name": self.collection_name, "total_chunks": count}

    def delete_by_source(self, source: str):
        collection = self.vectorstore._collection
        results = collection.get(where={"source": source})
        if results["ids"]:
            collection.delete(ids=results["ids"])
            logger.info(f"Deleted {len(results['ids'])} chunks for source: {source}")
        return len(results.get("ids", []))
