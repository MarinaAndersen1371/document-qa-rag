from pathlib import Path

from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.indexing import DocumentIndexer
from document_qa.vectorstore.chroma_store import ChromaStore

indexer = DocumentIndexer(
    embedding_model=OllamaEmbeddings(),
    vector_store=ChromaStore(collection_name="test_index_directory_collection"),
)

indexed_count = indexer.index_directory(
    directory=Path("data/documents"),
)

print("Indexed chunks:", indexed_count)
print("Stored chunks:", indexer.vector_store.count())
