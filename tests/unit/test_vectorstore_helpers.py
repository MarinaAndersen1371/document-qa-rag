import pytest

from document_qa.models import Document
from document_qa.vectorstore.ids import build_chunk_id
from document_qa.vectorstore.metadata import build_chunk_metadata


def test_build_chunk_id_is_deterministic():
    document = Document(
        content="Example text",
        source="example.txt",
        file_type="txt",
        chunk_index=2,
    )

    assert build_chunk_id(document) == "example.txt::chunk::2"
    assert build_chunk_id(document) == build_chunk_id(document)


def test_build_chunk_id_requires_chunk_index():
    document = Document(
        content="Example text",
        source="example.txt",
        file_type="txt",
    )

    with pytest.raises(ValueError, match="chunk_index"):
        build_chunk_id(document)


def test_build_chunk_metadata_includes_available_fields():
    document = Document(
        content="Example text",
        source="example.pdf",
        file_type="pdf",
        page=3,
        chunk_index=1,
    )

    assert build_chunk_metadata(document) == {
        "source": "example.pdf",
        "file_type": "pdf",
        "page": 3,
        "chunk_index": 1,
    }


def test_build_chunk_metadata_omits_missing_optional_fields():
    document = Document(
        content="Example text",
        source="example.txt",
        file_type="txt",
    )

    assert build_chunk_metadata(document) == {
        "source": "example.txt",
        "file_type": "txt",
    }
