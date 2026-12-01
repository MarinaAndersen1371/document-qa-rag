from document_qa.models import Document


def build_chunk_id(document: Document) -> str:
    """Create a stable ID from a document's source and chunk index."""

    if document.chunk_index is None:
        raise ValueError("Document must have a chunk_index")

    return f"{document.source}::chunk::{document.chunk_index}"
