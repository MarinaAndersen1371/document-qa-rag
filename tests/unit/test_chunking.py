import pytest

from document_qa.chunking.splitter import split_document
from document_qa.models import Document


def test_split_document_assigns_sequential_chunk_indices():
    document = Document(
        content="abcdefghij",
        source="example.txt",
        file_type="txt",
    )

    chunks = split_document(
        document,
        chunk_size=4,
        chunk_overlap=1,
    )

    assert [chunk.content for chunk in chunks] == [
        "abcd",
        "defg",
        "ghij",
    ]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap", "message"),
    [
        (0, 0, "chunk_size"),
        (4, -1, "chunk_overlap"),
        (4, 4, "chunk_overlap"),
    ],
)
def test_split_document_rejects_invalid_parameters(
    chunk_size: int,
    chunk_overlap: int,
    message: str,
):
    document = Document(
        content="Some text",
        source="example.txt",
        file_type="txt",
    )

    with pytest.raises(ValueError, match=message):
        split_document(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
