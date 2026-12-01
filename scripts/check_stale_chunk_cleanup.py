from pathlib import Path
from tempfile import TemporaryDirectory

from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.indexing import DocumentIndexer
from document_qa.vectorstore.chroma_store import ChromaStore

store = ChromaStore(collection_name="test_stale_chunk_cleanup_collection")

indexer = DocumentIndexer(
    embedding_model=OllamaEmbeddings(),
    vector_store=store,
)

with TemporaryDirectory() as temporary_directory:
    documents_directory = Path(temporary_directory)
    document_path = documents_directory / "sample.txt"

    # First version: produces multiple chunks.
    document_path.write_text(
        "This is sample document content. " * 30,
        encoding="utf-8",
    )

    first_count = indexer.index_directory(
        documents_directory,
        chunk_size=100,
        chunk_overlap=20,
    )

    print("Chunks after first indexing:", first_count)
    print("Stored chunks:", store.count())

    # Updated version: produces only one chunk.
    document_path.write_text(
        "This is the updated document.",
        encoding="utf-8",
    )

    second_count = indexer.index_directory(
        documents_directory,
        chunk_size=100,
        chunk_overlap=20,
    )

    print("Chunks after re-indexing:", second_count)
    print("Stored chunks:", store.count())
