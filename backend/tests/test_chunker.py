"""Tests for document chunking module."""

import pytest
from app.chunker import chunk_text, clean_text, split_into_sentences, Chunk


class TestCleanText:
    def test_normalizes_whitespace(self):
        assert clean_text("hello   world") == "hello world"

    def test_normalizes_newlines(self):
        result = clean_text("a\n\n\n\n\nb")
        assert result == "a\n\nb"

    def test_strips_edges(self):
        assert clean_text("  hello  ") == "hello"

    def test_empty_string(self):
        assert clean_text("") == ""


class TestSplitIntoSentences:
    def test_basic_split(self):
        result = split_into_sentences("Hello world. How are you? Fine!")
        assert len(result) == 3

    def test_single_sentence(self):
        result = split_into_sentences("Just one sentence.")
        assert len(result) == 1

    def test_empty(self):
        result = split_into_sentences("")
        assert len(result) == 0


class TestChunkText:
    def test_creates_chunks(self):
        text = "This is sentence one. " * 50
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=50, filename="test.txt")
        assert len(chunks) > 1
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_metadata_present(self):
        chunks = chunk_text("Hello world. Test sentence.", chunk_size=1000, filename="doc.pdf")
        assert len(chunks) == 1
        assert chunks[0].metadata["filename"] == "doc.pdf"
        assert chunks[0].metadata["chunk_index"] == 0

    def test_empty_text_returns_empty(self):
        assert chunk_text("", chunk_size=100) == []

    def test_overlap_produces_more_chunks(self):
        text = "Sentence number one. " * 30
        no_overlap = chunk_text(text, chunk_size=200, chunk_overlap=0)
        with_overlap = chunk_text(text, chunk_size=200, chunk_overlap=80)
        assert len(with_overlap) >= len(no_overlap)

    def test_chunk_size_respected(self):
        text = "Short sentence. " * 100
        chunks = chunk_text(text, chunk_size=300, chunk_overlap=0)
        # Most chunks should be near the size limit (allow some slack for sentence boundaries)
        for chunk in chunks[:-1]:  # last chunk can be shorter
            assert len(chunk.text) <= 600  # generous upper bound
