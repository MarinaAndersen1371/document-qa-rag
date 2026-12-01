from document_qa.models import Document


def build_chunk_metadata(document: Document) -> dict[str, str | int]:
    """Convert document fields into ChromaDB-compatible metadata."""

    metadata: dict[str, str | int] = {
        "source": document.source,
        "file_type": document.file_type,
    }

    if document.page is not None:
        metadata["page"] = document.page

    if document.chunk_index is not None:
        metadata["chunk_index"] = document.chunk_index

    return metadata
