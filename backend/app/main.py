"""FastAPI application entry point."""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.models import (
    QueryRequest,
    QueryResponse,
    IngestResponse,
    HealthResponse,
)
from app.rag import ingest_document, query_rag
from app.vectorstore import vector_store
from app.config import settings

app = FastAPI(
    title="NeuralSearch API",
    description="RAG-Powered Semantic Search Engine",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        documents_count=vector_store.get_document_count(),
        embedding_model=settings.EMBEDDING_MODEL,
    )


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    allowed = (".pdf", ".txt", ".md")
    if not any(file.filename.lower().endswith(ext) for ext in allowed):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {allowed}",
        )

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    chunks_created = ingest_document(file.filename, content)
    return IngestResponse(
        filename=file.filename,
        chunks_created=chunks_created,
        status="ingested",
    )


@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    result = query_rag(
        question=request.question,
        top_k=request.top_k,
        llm_provider=request.llm_provider,
    )
    return QueryResponse(**result)


@app.get("/api/documents")
async def list_documents():
    return vector_store.list_documents()


@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    success = vector_store.delete_by_filename(filename)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "deleted", "filename": filename}
