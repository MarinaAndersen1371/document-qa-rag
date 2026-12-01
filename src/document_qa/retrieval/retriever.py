from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.vectorstore.chroma_store import ChromaStore


class Retriever:
    """Retrieve relevant document chunks using vector similarity."""

    def __init__(
        self,
        embedding_model: OllamaEmbeddings,
        vector_store: ChromaStore,
    ) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def search(
        self,
        query: str,
        n_results: int = 3,
    ) -> list[dict]:
        """Return the most relevant document chunks."""

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if n_results <= 0:
            raise ValueError("n_results must be greater than zero")

        query_vector = self.embedding_model.embed_text(query)

        results = self.vector_store.collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        retrieved_chunks = []

        for index, document in enumerate(results["documents"][0]):
            retrieved_chunks.append(
                {
                    "content": document,
                    "metadata": results["metadatas"][0][index],
                    "distance": results["distances"][0][index],
                }
            )

        return retrieved_chunks
