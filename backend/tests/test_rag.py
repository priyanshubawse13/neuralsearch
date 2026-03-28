"""Tests for RAG pipeline (mocked dependencies)."""

import pytest
from unittest.mock import patch, MagicMock


class TestIngestDocument:
    @patch("app.rag.vector_store")
    @patch("app.rag.chunk_text")
    def test_ingest_text_file(self, mock_chunk, mock_vs):
        mock_chunk.return_value = [MagicMock(text="chunk1", metadata={"filename": "test.txt"})]
        mock_vs.add_chunks.return_value = 1

        from app.rag import ingest_document
        count = ingest_document("test.txt", b"Hello world content here.")
        assert count == 1
        mock_chunk.assert_called_once()

    @patch("app.rag.vector_store")
    @patch("app.rag.chunk_text")
    @patch("app.rag.extract_text_from_pdf")
    def test_ingest_pdf_file(self, mock_extract, mock_chunk, mock_vs):
        mock_extract.return_value = "extracted text"
        mock_chunk.return_value = [MagicMock()]
        mock_vs.add_chunks.return_value = 1

        from app.rag import ingest_document
        count = ingest_document("doc.pdf", b"%PDF-fake")
        assert count == 1
        mock_extract.assert_called_once()


class TestQueryRag:
    @patch("app.rag.build_rag_chain")
    @patch("app.rag.vector_store")
    def test_query_with_results(self, mock_vs, mock_chain_builder):
        mock_vs.query.return_value = [
            {"text": "relevant text", "metadata": {"filename": "test.txt"}, "relevance_score": 0.95}
        ]
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "The answer is 42."
        mock_chain_builder.return_value = mock_chain

        from app.rag import query_rag
        result = query_rag("What is the answer?")
        assert result["answer"] == "The answer is 42."
        assert len(result["sources"]) == 1

    @patch("app.rag.vector_store")
    def test_query_no_results(self, mock_vs):
        mock_vs.query.return_value = []

        from app.rag import query_rag
        result = query_rag("Unknown question")
        assert "No relevant documents" in result["answer"]
        assert result["sources"] == []
