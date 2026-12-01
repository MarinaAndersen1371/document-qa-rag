from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings


def main() -> None:
    embeddings = OllamaEmbeddings()

    sample_text = (
        "Northstar Technologies requires employees "
        "to use multi-factor authentication outside "
        "the corporate network."
    )

    vector = embeddings.embed_text(sample_text)

    print(f"Model: {embeddings.model}")
    print(f"Embedding dimensions: {len(vector)}")
    print(f"First five values: {vector[:5]}")

    sample_texts = [
        "Production deployments happen on Tuesdays and Thursdays.",
        "Critical business data is backed up every 24 hours.",
    ]

    vectors = embeddings.embed_documents(sample_texts)

    print(f"\nBatch embedding count: {len(vectors)}")
    print(f"Vector dimensions: {[len(v) for v in vectors]}")


if __name__ == "__main__":
    main()
