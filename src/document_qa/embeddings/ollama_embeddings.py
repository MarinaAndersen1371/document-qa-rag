import ollama


class OllamaEmbeddings:
    """Generate text embeddings using a local Ollama model."""

    def __init__(self, model: str = "nomic-embed-text") -> None:
        self.model = model

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text."""

        if not text.strip():
            raise ValueError("Text cannot be empty")

        response = ollama.embed(
            model=self.model,
            input=text,
        )

        return response["embeddings"][0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for multiple texts."""

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty strings")

        response = ollama.embed(
            model=self.model,
            input=texts,
        )

        return response["embeddings"]
