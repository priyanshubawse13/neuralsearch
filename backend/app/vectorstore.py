"""ChromaDB vector store operations."""

import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings
from app.embeddings import embedding_engine
from app.chunker import Chunk


class VectorStore:
    """Manages ChromaDB collection for document storage and retrieval."""

    def __init__(self):
        self.client = chromadb.Client(
            ChromaSettings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=settings.CHROMA_PERSIST_DIR,
                anonymized_telemetry=False,
            )
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Add document chunks with embeddings to the vector store."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        metadatas = [c.metadata for c in chunks]
        embeddings = embedding_engine.embed_texts(texts)

        ids = [
            f"{chunks[0].metadata['filename']}_{i}" for i in range(len(chunks))
        ]

        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    def query(self, query_text: str, top_k: int = 5) -> list[dict]:
        """Retrieve the most relevant chunks for a query."""
        query_embedding = embedding_engine.embed_query(query_text)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        sources = []
        if results and results["documents"]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                sources.append(
                    {
                        "text": doc,
                        "metadata": meta,
                        "relevance_score": round(1 - dist, 4),
                    }
                )
        return sources

    def get_document_count(self) -> int:
        """Return total number of chunks in the collection."""
        return self.collection.count()

    def delete_by_filename(self, filename: str) -> bool:
        """Delete all chunks belonging to a specific file."""
        results = self.collection.get(where={"filename": filename})
        if results and results["ids"]:
            self.collection.delete(ids=results["ids"])
            return True
        return False

    def list_documents(self) -> list[dict]:
        """List unique documents and their chunk counts."""
        all_meta = self.collection.get(include=["metadatas"])
        doc_counts: dict[str, int] = {}
        if all_meta and all_meta["metadatas"]:
            for meta in all_meta["metadatas"]:
                fname = meta.get("filename", "unknown")
                doc_counts[fname] = doc_counts.get(fname, 0) + 1
        return [
            {"id": fname, "filename": fname, "chunk_count": count}
            for fname, count in doc_counts.items()
        ]


# Singleton
vector_store = VectorStore()
