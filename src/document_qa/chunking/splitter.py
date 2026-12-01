from document_qa.models import Document


def split_document(
    document: Document,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Split a document into overlapping character-based chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    content = document.content
    chunks = []
    start = 0

    while start < len(content):
        end = min(start + chunk_size, len(content))
        chunk_text = content[start:end].strip()

        if chunk_text:
            chunk_index = len(chunks)

            chunks.append(
                document.model_copy(
                    update={
                        "content": chunk_text,
                        "chunk_index": chunk_index,
                    }
                )
            )

        if end == len(content):
            break

        start = end - chunk_overlap

    return chunks
