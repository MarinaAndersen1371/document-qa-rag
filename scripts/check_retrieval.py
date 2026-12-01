from pathlib import Path

from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.retrieval.retriever import Retriever
from document_qa.vectorstore.chroma_store import ChromaStore


def main() -> None:
    embedding_model = OllamaEmbeddings()

    vector_store = ChromaStore(
        persist_directory=Path("data/chroma_db"),
        collection_name="test_collection",
    )

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    # query = "What are the requirements for remote access security?"
    query = "multi-factor authentication outside the corporate network"

    results = retriever.search(query, n_results=2)

    print(f"Question: {query}")
    print(f"Retrieved chunks: {len(results)}")

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}")
        print(f"Source: {result['metadata']['source']}")
        print(f"Distance: {result['distance']:.4f}")
        print(f"Content: {result['content']}")


if __name__ == "__main__":
    main()
