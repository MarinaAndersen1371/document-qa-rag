from pathlib import Path

from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.vectorstore.chroma_store import ChromaStore


def main() -> None:
    embedding_model = OllamaEmbeddings()

    sample_documents = [
        "Employees must use multi-factor authentication outside the corporate network.",
        "Production deployments happen on Tuesdays and Thursdays.",
    ]

    vectors = embedding_model.embed_documents(sample_documents)

    store = ChromaStore(
        persist_directory=Path("data/chroma_db"),
        collection_name="test_collection",
    )

    store.add_documents(
        ids=["test-001", "test-002"],
        documents=sample_documents,
        embeddings=vectors,
        metadatas=[
            {"source": "it_security_policy.txt", "chunk_index": 0},
            {"source": "operations_manual.docx", "chunk_index": 0},
        ],
    )

    print(f"Stored chunks: {store.count()}")
    print("Vector storage test completed.")


if __name__ == "__main__":
    main()
