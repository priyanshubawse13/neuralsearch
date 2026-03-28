"""Document chunking with NLP-aware splitting and configurable overlap."""

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    metadata: dict


def clean_text(text: str) -> str:
    """Normalize whitespace and remove control characters."""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_sentences(text: str) -> list[str]:
    """Basic sentence tokenization using regex."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    filename: str = "unknown",
) -> list[Chunk]:
    """
    Split text into overlapping chunks.
    Uses sentence boundaries to avoid mid-sentence splits.
    """
    text = clean_text(text)
    if not text:
        return []

    sentences = split_into_sentences(text)
    chunks = []
    current_chunk_sentences = []
    current_length = 0

    for sentence in sentences:
        sent_len = len(sentence)

        if current_length + sent_len > chunk_size and current_chunk_sentences:
            chunk_text_str = " ".join(current_chunk_sentences)
            chunks.append(
                Chunk(
                    text=chunk_text_str,
                    metadata={
                        "filename": filename,
                        "chunk_index": len(chunks),
                        "char_count": len(chunk_text_str),
                    },
                )
            )

            # Overlap: keep trailing sentences up to chunk_overlap chars
            overlap_sentences = []
            overlap_len = 0
            for s in reversed(current_chunk_sentences):
                if overlap_len + len(s) <= chunk_overlap:
                    overlap_sentences.insert(0, s)
                    overlap_len += len(s)
                else:
                    break
            current_chunk_sentences = overlap_sentences
            current_length = overlap_len

        current_chunk_sentences.append(sentence)
        current_length += sent_len

    # Final chunk
    if current_chunk_sentences:
        chunk_text_str = " ".join(current_chunk_sentences)
        chunks.append(
            Chunk(
                text=chunk_text_str,
                metadata={
                    "filename": filename,
                    "chunk_index": len(chunks),
                    "char_count": len(chunk_text_str),
                },
            )
        )

    return chunks


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes using pypdf."""
    from pypdf import PdfReader
    import io

    reader = PdfReader(io.BytesIO(pdf_bytes))
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n\n".join(text_parts)
