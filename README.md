# RAG Document Q&A

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-FF6B35?style=flat-square)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?style=flat-square&logo=openai&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=flat-square&logo=docker&logoColor=white)

A production-quality **Retrieval-Augmented Generation (RAG)** system that lets you upload documents and ask natural-language questions against them. Built with FastAPI, LangChain, ChromaDB, and OpenAI — deployable in one command via Docker.

---

## Architecture

```
                         ┌─────────────────────────────────────┐
                         │          User / Browser              │
                         │  (Drag-drop upload + Chat UI)        │
                         └──────────────┬──────────────────────┘
                                        │ HTTP / REST
                         ┌──────────────▼──────────────────────┐
                         │         FastAPI Application          │
                         │  POST /api/documents/upload          │
                         │  POST /api/query                     │
                         │  GET  /api/documents/stats           │
                         └───────┬──────────────┬──────────────┘
                                 │              │
               ┌─────────────────▼──┐    ┌──────▼──────────────────┐
               │   RAG Pipeline     │    │   Vector Store           │
               │                    │    │                          │
               │  1. Load document  │    │  ChromaDB (persistent)   │
               │  2. Chunk text     │───▶│  OpenAI Embeddings       │
               │  3. Embed chunks   │    │  Similarity search       │
               │  4. Store vectors  │    └──────────────────────────┘
               │                    │
               │  Query time:       │    ┌──────────────────────────┐
               │  1. Embed question │    │   OpenAI GPT-4o-mini     │
               │  2. Top-K search   │───▶│   (LangChain LCEL chain) │
               │  3. Build context  │    │   Grounded answer gen    │
               │  4. LLM generate   │    └──────────────────────────┘
               └────────────────────┘
```

---

## Key Features

- **Document Ingestion** — Upload PDF, TXT, and Markdown files via drag-and-drop or REST API
- **Semantic Chunking** — Recursive character text splitter with configurable chunk size and overlap
- **Vector Search** — ChromaDB with OpenAI `text-embedding-3-small` for semantic similarity
- **Grounded Answers** — GPT-4o-mini answers strictly from retrieved context, never hallucinating
- **Source Citations** — Every answer includes ranked source passages with relevance scores
- **Beautiful UI** — Dark-theme single-page app with chat interface, upload zone, and live stats
- **Demo Mode** — Works without an API key using `FakeEmbeddings` and a mock LLM
- **Production Ready** — CORS, error handling, file validation, Docker + Compose, health endpoint

---

## Quick Start

### Without Docker

```bash
# 1. Clone and enter directory
git clone https://github.com/yourusername/rag-document-qa.git
cd rag-document-qa

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 5. Run the server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://localhost:8000](http://localhost:8000) for the chat UI, or [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive API docs.

### With Docker

```bash
# Build and start
OPENAI_API_KEY=sk-... docker compose up --build

# Or export first
export OPENAI_API_KEY=sk-...
docker compose up --build
```

Data persists in the `rag_data` Docker volume across restarts.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/health` | Health check — returns `{"status": "healthy"}` |
| `POST` | `/api/documents/upload` | Upload a PDF or text file for ingestion |
| `GET`  | `/api/documents/stats` | Total chunk count for the collection |
| `POST` | `/api/query` | Ask a question against all ingested documents |
| `GET`  | `/docs` | Interactive Swagger UI |
| `GET`  | `/redoc` | ReDoc API documentation |

---

## How RAG Works

1. **Ingestion** — Documents are loaded, split into overlapping chunks (default 1000 chars / 200 overlap), and each chunk is converted to a vector embedding via the OpenAI Embeddings API.

2. **Storage** — Embeddings are stored in ChromaDB (a local persistent vector database) alongside the original text and metadata (filename, page number, document ID).

3. **Retrieval** — At query time, the question is embedded using the same model. ChromaDB finds the Top-K most similar chunks using cosine similarity.

4. **Generation** — The retrieved chunks are formatted as context and passed to GPT-4o-mini with a strict prompt instructing it to answer only from the provided context. The LangChain LCEL chain handles prompt assembly, LLM call, and output parsing.

5. **Response** — The API returns the answer, the model used, processing time, and all source passages with their relevance scores.

---

## Configuration

All settings are controlled via environment variables (or `.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | *(required for real answers)* | Your OpenAI API key |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Where ChromaDB stores its data |
| `UPLOAD_DIR` | `./uploads` | Temp storage for uploaded files |
| `CHUNK_SIZE` | `1000` | Max characters per chunk |
| `CHUNK_OVERLAP` | `200` | Character overlap between chunks |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `LLM_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `TOP_K_RESULTS` | `5` | Default number of chunks to retrieve |

---

## Example API Calls

### Upload a document

```bash
curl -X POST http://localhost:8000/api/documents/upload \
  -F "file=@your-document.pdf"
```

```json
{
  "document_id": "a1b2c3d4-...",
  "filename": "your-document.pdf",
  "chunks_created": 42,
  "message": "Successfully ingested 'your-document.pdf' into 42 searchable chunks"
}
```

### Ask a question

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main conclusions?", "top_k": 5}'
```

```json
{
  "question": "What are the main conclusions?",
  "answer": "Based on the documents, the main conclusions are...",
  "sources": [
    {
      "content": "...relevant passage...",
      "source": "your-document.pdf",
      "page": 3,
      "score": 0.8741
    }
  ],
  "model": "gpt-4o-mini",
  "processing_time_ms": 1243.5
}
```

### Check stats

```bash
curl http://localhost:8000/api/documents/stats
```

```json
{
  "collection_name": "documents",
  "document_count": 0,
  "total_chunks": 42
}
```

---

## Frontend

The included single-page UI is served at [http://localhost:8000](http://localhost:8000) and provides:

- Drag-and-drop file upload with progress indicator
- Live document list with chunk counts
- Chat interface with markdown rendering
- Collapsible source citations with relevance score badges (green/yellow/red)
- Configurable Top-K retrieval slider
- Real-time API health indicator

---

## Project Structure

```
rag-document-qa/
├── app/
│   ├── api/
│   │   ├── documents.py    # Upload & stats endpoints
│   │   └── query.py        # Question-answering endpoint
│   ├── rag/
│   │   ├── chunker.py      # RecursiveCharacterTextSplitter wrapper
│   │   ├── embeddings.py   # OpenAI / Fake embeddings factory
│   │   ├── retriever.py    # ChromaDB vector store wrapper
│   │   └── pipeline.py     # Full RAG pipeline (ingest + query)
│   ├── config.py           # Pydantic settings
│   ├── models.py           # Request / response schemas
│   └── main.py             # FastAPI app entry point
├── frontend/
│   └── index.html          # Self-contained chat UI
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## License

MIT
