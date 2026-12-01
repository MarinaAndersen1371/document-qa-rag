from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.models import Document
from document_qa.vectorstore.chroma_store import ChromaStore

chunks = [
    Document(
        content="Multi-factor authentication is mandatory outside the corporate network.",
        source="it_security_policy.txt",
        file_type="txt",
        chunk_index=0,
    ),
    Document(
        content="Critical business data is backed up every 24 hours.",
        source="it_security_policy.txt",
        file_type="txt",
        chunk_index=1,
    ),
]

embedding_model = OllamaEmbeddings()
embeddings = embedding_model.embed_documents([chunk.content for chunk in chunks])

store = ChromaStore(collection_name="test_add_chunks_collection")
store.add_chunks(chunks, embeddings)

print("Stored chunks:", store.count())
print(
    "Stored records:",
    store.collection.get(include=["documents", "metadatas"]),
)
