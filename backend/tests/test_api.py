"""Tests for FastAPI endpoints."""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


class TestHealthEndpoint:
    @patch("app.main.vector_store")
    def test_health_returns_200(self, mock_vs):
        mock_vs.get_document_count.return_value = 5
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["documents_count"] == 5


class TestIngestEndpoint:
    @patch("app.main.ingest_document")
    def test_ingest_text_file(self, mock_ingest):
        mock_ingest.return_value = 3
        response = client.post(
            "/api/ingest",
            files={"file": ("test.txt", b"Some content here", "text/plain")},
        )
        assert response.status_code == 200
        assert response.json()["chunks_created"] == 3

    def test_ingest_unsupported_format(self):
        response = client.post(
            "/api/ingest",
            files={"file": ("image.jpg", b"fake", "image/jpeg")},
        )
        assert response.status_code == 400


class TestQueryEndpoint:
    @patch("app.main.query_rag")
    def test_query_success(self, mock_rag):
        mock_rag.return_value = {
            "answer": "Test answer",
            "sources": [{"text": "ctx", "metadata": {}, "relevance_score": 0.9}],
            "query": "test?",
        }
        response = client.post(
            "/api/query",
            json={"question": "What is this?", "top_k": 3},
        )
        assert response.status_code == 200
        assert response.json()["answer"] == "Test answer"

    def test_query_empty_question(self):
        response = client.post("/api/query", json={"question": "", "top_k": 3})
        assert response.status_code == 422


class TestDocumentsEndpoint:
    @patch("app.main.vector_store")
    def test_list_documents(self, mock_vs):
        mock_vs.list_documents.return_value = [
            {"id": "test.txt", "filename": "test.txt", "chunk_count": 5}
        ]
        response = client.get("/api/documents")
        assert response.status_code == 200
        assert len(response.json()) == 1
