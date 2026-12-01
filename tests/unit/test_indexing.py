from pathlib import Path

import pytest

from document_qa.indexing import DocumentIndexer
from document_qa.models import Document


@pytest.fixture
def indexer():
    return DocumentIndexer(
        embedding_model=None,
        vector_store=None,
    )


@pytest.fixture
def sample_chunks():
    return [
        Document(
            content="First chunk.",
            source="example.txt",
            file_type="txt",
            chunk_index=0,
        ),
        Document(
            content="Second chunk.",
            source="example.txt",
            file_type="txt",
            chunk_index=1,
        ),
    ]


def test_chunk_documents_splits_documents_and_preserves_metadata(indexer):
    document = Document(
        content="abcdefghij",
        source="example.txt",
        file_type="txt",
    )

    chunks = indexer.chunk_documents(
        [document],
        chunk_size=4,
        chunk_overlap=1,
    )

    assert [chunk.content for chunk in chunks] == [
        "abcd",
        "defg",
        "ghij",
    ]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]
    assert all(chunk.source == "example.txt" for chunk in chunks)
    assert all(chunk.file_type == "txt" for chunk in chunks)


def test_discover_documents_returns_supported_files_sorted(
    indexer,
    tmp_path: Path,
):
    (tmp_path / "b.txt").write_text("text", encoding="utf-8")
    (tmp_path / "a.PDF").write_text("placeholder", encoding="utf-8")
    (tmp_path / "c.docx").write_text("placeholder", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("data", encoding="utf-8")

    paths = indexer.discover_documents(tmp_path)

    assert [path.name for path in paths] == [
        "a.PDF",
        "b.txt",
        "c.docx",
    ]


def test_discover_documents_rejects_missing_directory(
    indexer,
    tmp_path: Path,
):
    with pytest.raises(FileNotFoundError):
        indexer.discover_documents(tmp_path / "missing")


def test_discover_documents_rejects_file_path(
    indexer,
    tmp_path: Path,
):
    file_path = tmp_path / "not_a_directory.txt"
    file_path.write_text("text", encoding="utf-8")

    with pytest.raises(ValueError, match="Not a directory"):
        indexer.discover_documents(file_path)


def test_preprocess_documents_normalizes_content_and_preserves_metadata(indexer):
    document = Document(
        content="  First line.\r\nSecond line.  ",
        source="example.txt",
        file_type="txt",
    )

    processed_documents = indexer.preprocess_documents([document])

    assert len(processed_documents) == 1
    assert processed_documents[0].content == "First line.\nSecond line."
    assert processed_documents[0].source == "example.txt"
    assert processed_documents[0].file_type == "txt"
    assert processed_documents[0] is not document


def test_load_documents_loads_multiple_supported_files(
    indexer,
    tmp_path: Path,
):
    (tmp_path / "first.txt").write_text(
        "First document.",
        encoding="utf-8",
    )
    (tmp_path / "second.txt").write_text(
        "Second document.",
        encoding="utf-8",
    )

    file_paths = indexer.discover_documents(tmp_path)
    documents = indexer.load_documents(file_paths)

    assert len(documents) == 2
    assert [document.source for document in documents] == [
        "first.txt",
        "second.txt",
    ]
    assert [document.content for document in documents] == [
        "First document.",
        "Second document.",
    ]


def test_embed_chunks_uses_embedding_model(indexer, sample_chunks):
    class FakeEmbeddingModel:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2], [0.3, 0.4]]

    indexer.embedding_model = FakeEmbeddingModel()

    embeddings = indexer.embed_chunks(sample_chunks)

    assert embeddings == [
        [0.1, 0.2],
        [0.3, 0.4],
    ]


def test_store_chunks_uses_vector_store(indexer, sample_chunks):
    class FakeVectorStore:
        def add_chunks(
            self,
            chunks: list[Document],
            embeddings: list[list[float]],
        ) -> int:
            assert chunks == sample_chunks
            assert embeddings == [
                [0.1, 0.2],
                [0.3, 0.4],
            ]
            return len(chunks)

    indexer.vector_store = FakeVectorStore()

    embeddings = [
        [0.1, 0.2],
        [0.3, 0.4],
    ]

    stored_count = indexer.store_chunks(sample_chunks, embeddings)

    assert stored_count == 2


def test_index_directory_returns_zero_when_no_documents_exist(
    indexer,
    tmp_path: Path,
):
    indexed_count = indexer.index_directory(tmp_path)

    assert indexed_count == 0
