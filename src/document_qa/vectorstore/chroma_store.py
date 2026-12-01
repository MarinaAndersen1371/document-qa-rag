from pathlib import Path

import chromadb

from document_qa.models import Document
from document_qa.vectorstore.ids import build_chunk_id
from document_qa.vectorstore.metadata import build_chunk_metadata


class ChromaStore:
    """Persistent vector storage using ChromaDB."""

    def __init__(
        self,
        persist_directory: Path = Path("data/chroma_db"),
        collection_name: str = "document_chunks",
        # collection_name="test_indexing_collection",
    ) -> None:
        self.client = chromadb.PersistentClient(path=str(persist_directory))

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ) -> None:
        """Store document chunks, vectors, and metadata."""

        if not (len(ids) == len(documents) == len(embeddings) == len(metadatas)):
            raise ValueError("All input lists must have equal lengths")

        if not ids:
            return

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def count(self) -> int:
        """Return the number of stored chunks."""

        return self.collection.count()

    def add_chunks(
        self,
        chunks: list[Document],
        embeddings: list[list[float]],
    ) -> None:
        """Store document chunks using deterministic IDs and metadata."""

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have equal lengths")

        if not chunks:
            return

        self.add_documents(
            ids=[build_chunk_id(chunk) for chunk in chunks],
            documents=[chunk.content for chunk in chunks],
            embeddings=embeddings,
            metadatas=[build_chunk_metadata(chunk) for chunk in chunks],
        )

    def delete_by_source(self, source: str) -> None:
        """Delete all stored chunks belonging to a document source."""

        if not source.strip():
            raise ValueError("Source cannot be empty")

        self.collection.delete(where={"source": source})
