import pytest

from document_qa.retrieval.retriever import Retriever


def test_search_embeds_query_and_returns_retrieved_chunks():
    class FakeEmbeddingModel:
        def embed_text(self, text: str) -> list[float]:
            assert text == "find the policy"
            return [0.1, 0.2]

    class FakeCollection:
        def query(
            self,
            query_embeddings: list[list[float]],
            n_results: int,
            include: list[str],
        ) -> dict:
            assert query_embeddings == [[0.1, 0.2]]
            assert n_results == 2
            assert include == ["documents", "metadatas", "distances"]

            return {
                "documents": [["Relevant text", "Other text"]],
                "metadatas": [[{"source": "policy.txt"}, {"source": "guide.pdf"}]],
                "distances": [[0.1, 0.4]],
            }

    class FakeVectorStore:
        collection = FakeCollection()

    retriever = Retriever(
        embedding_model=FakeEmbeddingModel(),
        vector_store=FakeVectorStore(),
    )

    results = retriever.search("find the policy", n_results=2)

    assert results == [
        {
            "content": "Relevant text",
            "metadata": {"source": "policy.txt"},
            "distance": 0.1,
        },
        {
            "content": "Other text",
            "metadata": {"source": "guide.pdf"},
            "distance": 0.4,
        },
    ]


def test_search_rejects_empty_query_and_nonpositive_result_count():
    retriever = Retriever(
        embedding_model=None,
        vector_store=None,
    )

    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.search("   ")

    with pytest.raises(ValueError, match="n_results must be greater than zero"):
        retriever.search("valid query", n_results=0)
