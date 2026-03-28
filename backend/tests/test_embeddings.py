"""Tests for embedding engine (mocked to avoid model download in CI)."""

import pytest
from unittest.mock import patch, MagicMock
import numpy as np


class TestEmbeddingEngine:
    @patch("app.embeddings.SentenceTransformer")
    def test_embed_texts_returns_list(self, mock_st_class):
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        mock_st_class.return_value = mock_model

        from app.embeddings import EmbeddingEngine
        engine = EmbeddingEngine(model_name="test-model")
        engine._model = mock_model

        result = engine.embed_texts(["hello", "world"])
        assert len(result) == 2
        assert len(result[0]) == 3

    @patch("app.embeddings.SentenceTransformer")
    def test_embed_query_returns_vector(self, mock_st_class):
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3]])
        mock_st_class.return_value = mock_model

        from app.embeddings import EmbeddingEngine
        engine = EmbeddingEngine(model_name="test-model")
        engine._model = mock_model

        result = engine.embed_query("test query")
        assert len(result) == 3

    def test_embed_texts_empty(self):
        from app.embeddings import EmbeddingEngine
        engine = EmbeddingEngine.__new__(EmbeddingEngine)
        result = engine.embed_texts([])
        assert result == []
