# NeuralSearch: RAG-Powered Semantic Search Engine

A production-grade Retrieval-Augmented Generation (RAG) pipeline that ingests documents, generates PyTorch-based sentence embeddings, stores them in ChromaDB, and synthesizes context-aware answers using LLM APIs.

## Architecture

```
Documents -> Chunking -> Embedding (PyTorch/SentenceTransformers)
    -> ChromaDB Vector Store -> Semantic Retrieval
        -> LLM Synthesis (OpenAI/Ollama) -> Answer + Sources
```

## Features

- **Document Ingestion**: Upload PDFs and text files with automatic chunking and overlap
- **PyTorch Embeddings**: SentenceTransformer-based embeddings with configurable models
- **Vector Database**: ChromaDB for persistent, sub-second semantic retrieval
- **Multi-LLM Support**: OpenAI GPT-4 and local Ollama (Llama 3) via LangChain
- **NLP Preprocessing**: Custom tokenization, chunking strategies, and overlap tuning
- **FastAPI Backend**: Async endpoints with streaming response support
- **React Frontend**: Real-time query interface with document upload

## Tech Stack

- **Backend**: Python 3.10+, FastAPI, LangChain, PyTorch, Hugging Face Transformers
- **Vector DB**: ChromaDB
- **Frontend**: React 18, Tailwind CSS
- **LLMs**: OpenAI API, Ollama (local)
- **CI/CD**: GitHub Actions

## Setup

### Prerequisites
- Python 3.10+
- Node.js 18+ (for frontend)
- (Optional) Ollama for local LLM inference

### Backend Setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp ../.env.example ../.env
# Edit .env with your API keys
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend Setup

```bash
cd frontend
npm install
npm start
```

### Running Tests

```bash
cd backend
pytest tests/ -v --cov=app
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/ingest` | Upload and ingest documents |
| POST | `/api/query` | Query the knowledge base |
| GET | `/api/documents` | List ingested documents |
| DELETE | `/api/documents/{id}` | Remove a document |
| GET | `/api/health` | Health check |

## Project Structure

```
neuralsearch/
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app entry
│   │   ├── config.py          # Settings from env
│   │   ├── embeddings.py      # PyTorch embedding engine
│   │   ├── chunker.py         # Document chunking with NLP
│   │   ├── vectorstore.py     # ChromaDB operations
│   │   ├── llm.py             # LLM integration (OpenAI/Ollama)
│   │   ├── rag.py             # RAG pipeline orchestration
│   │   └── models.py          # Pydantic schemas
│   ├── tests/
│   │   ├── test_chunker.py
│   │   ├── test_embeddings.py
│   │   ├── test_rag.py
│   │   └── test_api.py
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── index.js
│   │   └── components/
│   │       ├── SearchBar.jsx
│   │       ├── ResultCard.jsx
│   │       └── UploadPanel.jsx
│   ├── public/index.html
│   ├── package.json
│   └── tailwind.config.js
├── .github/workflows/ci.yml
├── .env.example
├── .gitignore
└── README.md
```

## License

MIT
