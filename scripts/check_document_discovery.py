from pathlib import Path

from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.indexing import DocumentIndexer
from document_qa.vectorstore.chroma_store import ChromaStore

indexer = DocumentIndexer(
    embedding_model=OllamaEmbeddings(),
    vector_store=ChromaStore(collection_name="test_document_discovery_collection"),
)

file_paths = indexer.discover_documents(Path("data/documents"))
documents = indexer.load_documents(file_paths)
processed_documents = indexer.preprocess_documents(documents)
chunks = indexer.chunk_documents(processed_documents)

print("Documents loaded:", len(documents))
print("Documents preprocessed:", len(processed_documents))
print("Total chunks:", len(chunks))

print("\nChunks by source:")
for source in sorted({chunk.source for chunk in chunks}):
    source_chunks = [chunk for chunk in chunks if chunk.source == source]
    print(f"- {source}: {len(source_chunks)} chunks")

print("\nFirst chunk:")
print("Source:", chunks[0].source)
print("Chunk index:", chunks[0].chunk_index)
print("Characters:", len(chunks[0].content))
print("Page:", chunks[0].page)

embeddings = indexer.embed_chunks(chunks)

print("Embedding vectors:", len(embeddings))
print("Vector dimensions:", len(embeddings[0]) if embeddings else 0)

indexer.store_chunks(chunks, embeddings)
print("Stored chunks:", indexer.vector_store.count())
