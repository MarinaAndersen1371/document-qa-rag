from pathlib import Path
from typing import ClassVar

from document_qa.chunking.splitter import split_document
from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.ingestion.loaders import load_document
from document_qa.ingestion.processor import preprocess_document
from document_qa.models import Document
from document_qa.vectorstore.chroma_store import ChromaStore


class DocumentIndexer:
    """Coordinate document ingestion, chunking, embedding, and storage."""

    SUPPORTED_EXTENSIONS: ClassVar[set[str]] = {".pdf", ".txt", ".docx"}

    def __init__(
        self,
        embedding_model: OllamaEmbeddings,
        vector_store: ChromaStore,
    ) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def discover_documents(self, directory: Path) -> list[Path]:
        """Find supported documents in a directory."""

        if not directory.exists():
            raise FileNotFoundError(directory)

        if not directory.is_dir():
            raise ValueError(f"Not a directory: {directory}")

        return sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )

    def load_documents(self, file_paths: list[Path]) -> list[Document]:
        """Load documents from a list of file paths."""

        documents = []

        for file_path in file_paths:
            documents.extend(load_document(file_path))

        return documents

    def preprocess_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:
        """Normalize the content of all documents."""

        return [preprocess_document(document) for document in documents]

    def chunk_documents(
        self,
        documents: list[Document],
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ) -> list[Document]:
        """Split all documents into overlapping chunks."""

        chunks = []

        for document in documents:
            chunks.extend(
                split_document(
                    document,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )

        return chunks

    def embed_chunks(self, chunks: list[Document]) -> list[list[float]]:
        """Generate an embedding vector for each chunk."""

        return self.embedding_model.embed_documents([chunk.content for chunk in chunks])

    def store_chunks(
        self,
        chunks: list[Document],
        embeddings: list[list[float]],
    ) -> int:
        """Store chunks and their embeddings in the vector store."""

        return self.vector_store.add_chunks(chunks, embeddings)

    def index_directory(
        self,
        directory: Path,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ) -> int:
        """Index all supported documents in a directory."""

        file_paths = self.discover_documents(directory)
        documents = self.load_documents(file_paths)
        processed_documents = self.preprocess_documents(documents)
        chunks = self.chunk_documents(
            processed_documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if not chunks:
            return 0

        sources = {chunk.source for chunk in chunks}

        for source in sources:
            self.vector_store.delete_by_source(source)

        embeddings = self.embed_chunks(chunks)
        self.store_chunks(chunks, embeddings)

        return len(chunks)
