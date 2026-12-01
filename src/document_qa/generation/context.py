def build_context(retrieved_chunks: list[dict]) -> str:
    """Format retrieved document chunks into a context string."""

    if not retrieved_chunks:
        return ""

    context_parts = []

    for chunk in retrieved_chunks:
        metadata = chunk["metadata"]

        source = metadata.get("source", "Unknown source")
        page = metadata.get("page")

        source_info = f"Source: {source}"

        if page is not None:
            source_info += f", Page: {page}"

        context_parts.append(f"{source_info}\n{chunk['content']}")

    return "\n\n---\n\n".join(context_parts)
