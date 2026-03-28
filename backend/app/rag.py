"""RAG pipeline orchestration: ingest documents, query with retrieval."""

from app.chunker import chunk_text, extract_text_from_pdf
from app.vectorstore import vector_store
from app.llm import build_rag_chain
from app.config import settings


def ingest_document(filename: str, content: bytes) -> int:
    """Ingest a document: extract text, chunk, embed, store."""
    if filename.lower().endswith(".pdf"):
        text = extract_text_from_pdf(content)
    else:
        text = content.decode("utf-8", errors="ignore")

    chunks = chunk_text(
        text=text,
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        filename=filename,
    )

    count = vector_store.add_chunks(chunks)
    return count


def query_rag(question: str, top_k: int = 5, llm_provider: str | None = None) -> dict:
    """Run a RAG query: retrieve context, generate answer."""
    sources = vector_store.query(question, top_k=top_k)

    if not sources:
        return {
            "answer": "No relevant documents found. Please ingest some documents first.",
            "sources": [],
            "query": question,
        }

    context = "\n\n".join(
        [
            f"[Source {i+1} | {s['metadata'].get('filename', 'unknown')}]: {s['text']}"
            for i, s in enumerate(sources)
        ]
    )

    chain = build_rag_chain(provider=llm_provider)
    answer = chain.invoke({"context": context, "question": question})

    return {
        "answer": answer,
        "sources": sources,
        "query": question,
    }
