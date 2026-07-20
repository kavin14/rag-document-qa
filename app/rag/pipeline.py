from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from typing import List, Tuple
import tempfile
import time
import os
from app.config import settings
from app.rag.chunker import DocumentChunker
from app.rag.retriever import VectorStoreRetriever
from app.models import QueryResponse, Source
import logging

logger = logging.getLogger(__name__)

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful AI assistant that answers questions based on provided context documents.

INSTRUCTIONS:
- Answer the question using ONLY the information in the context below
- If the context doesn't contain the answer, say "I don't have enough information to answer this question based on the provided documents"
- Be concise and accurate
- Cite specific parts of the context when relevant
- If asked for a list, use bullet points

CONTEXT:
{context}"""),
    ("human", "{question}"),
])


class RAGPipeline:
    def __init__(self, collection_name: str = None):
        self.collection_name = collection_name or settings.collection_name
        self.chunker = DocumentChunker()
        self.retriever = VectorStoreRetriever(collection_name)
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            if settings.openai_api_key and settings.openai_api_key != "sk-placeholder":
                self._llm = ChatOpenAI(
                    model=settings.llm_model,
                    temperature=0.1,
                    openai_api_key=settings.openai_api_key,
                )
            else:
                # Mock LLM for demo without API key
                from langchain_community.llms.fake import FakeListLLM
                self._llm = FakeListLLM(
                    responses=["This is a demo response. Set your OPENAI_API_KEY to get real answers."]
                )
        return self._llm

    def ingest_pdf(self, file_path: str, document_id: str, filename: str) -> int:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        for doc in documents:
            doc.metadata.update({
                "source": filename,
                "document_id": document_id,
                "file_type": "pdf",
            })
        chunks = self.chunker.chunk_documents(documents)
        self.retriever.add_documents(chunks)
        return len(chunks)

    def ingest_text(self, content: str, document_id: str, filename: str) -> int:
        documents = [Document(
            page_content=content,
            metadata={"source": filename, "document_id": document_id, "file_type": "text"}
        )]
        chunks = self.chunker.chunk_documents(documents)
        self.retriever.add_documents(chunks)
        return len(chunks)

    def query(self, question: str, top_k: int = 5) -> QueryResponse:
        start_time = time.time()

        # Retrieve relevant chunks
        results: List[Tuple] = self.retriever.similarity_search_with_score(question, k=top_k)

        if not results:
            return QueryResponse(
                question=question,
                answer="No documents have been uploaded yet. Please upload some documents first.",
                sources=[],
                model=settings.llm_model,
                processing_time_ms=round((time.time() - start_time) * 1000, 2),
            )

        # Format context
        context_parts = []
        sources = []
        for doc, score in results:
            context_parts.append(
                f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            )
            sources.append(Source(
                content=doc.page_content[:500],
                source=doc.metadata.get("source", "unknown"),
                page=doc.metadata.get("page"),
                score=round(float(score), 4),
            ))

        context = "\n\n---\n\n".join(context_parts)

        # Generate answer using LCEL chain
        chain = RAG_PROMPT | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

        processing_time = round((time.time() - start_time) * 1000, 2)

        return QueryResponse(
            question=question,
            answer=answer,
            sources=sources,
            model=settings.llm_model,
            processing_time_ms=processing_time,
        )

    def get_stats(self):
        return self.retriever.get_collection_stats()
