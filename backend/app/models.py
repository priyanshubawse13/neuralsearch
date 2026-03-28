from pydantic import BaseModel, Field
from typing import Optional


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    llm_provider: Optional[str] = None  # override default


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    query: str


class IngestResponse(BaseModel):
    filename: str
    chunks_created: int
    status: str


class DocumentInfo(BaseModel):
    id: str
    filename: str
    chunk_count: int


class HealthResponse(BaseModel):
    status: str
    documents_count: int
    embedding_model: str
