from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.retrieval.retriever import Retriever
from document_qa.vectorstore.chroma_store import ChromaStore


def test_retriever_finds_relevant_indexed_chunks():
    store = ChromaStore(collection_name="test_index_directory_collection")

    retriever = Retriever(
        embedding_model=OllamaEmbeddings(),
        vector_store=store,
    )

    results = retriever.search(
        query="multi-factor authentication outside the corporate network",
        n_results=3,
    )

    assert results
    assert any(
        result["metadata"]["source"] == "it_security_policy.txt" for result in results
    )
