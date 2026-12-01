from unittest.mock import Mock

import pytest

from document_qa.models import Document
from document_qa.vectorstore.chroma_store import ChromaStore


@pytest.fixture
def store():
    chroma_store = ChromaStore.__new__(ChromaStore)
    chroma_store.collection = Mock()
    return chroma_store


def test_add_documents_rejects_unequal_list_lengths(store):
    with pytest.raises(ValueError, match="equal lengths"):
        store.add_documents(
            ids=["id-1"],
            documents=["Document text"],
            embeddings=[],
            metadatas=[{"source": "example.txt"}],
        )


def test_add_documents_skips_empty_input(store):
    store.add_documents(
        ids=[],
        documents=[],
        embeddings=[],
        metadatas=[],
    )

    store.collection.upsert.assert_not_called()


def test_add_chunks_rejects_unequal_list_lengths(store):
    with pytest.raises(ValueError, match="equal lengths"):
        store.add_chunks(
            chunks=[
                Document(
                    content="Example text",
                    source="example.txt",
                    file_type="txt",
                    chunk_index=0,
                )
            ],
            embeddings=[],
        )


def test_add_chunks_skips_empty_input(store):
    store.add_chunks(chunks=[], embeddings=[])

    store.collection.upsert.assert_not_called()


def test_delete_by_source_rejects_empty_source(store):
    with pytest.raises(ValueError, match="Source cannot be empty"):
        store.delete_by_source("   ")

    store.collection.delete.assert_not_called()
