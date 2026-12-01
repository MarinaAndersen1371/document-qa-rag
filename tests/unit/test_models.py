import pytest
from pydantic import ValidationError

from document_qa.models import Citation, Document, QAResponse


def test_document_accepts_valid_data():
    document = Document(
        content="Example content",
        source="example.pdf",
        file_type="pdf",
        page=2,
        chunk_index=0,
    )

    assert document.content == "Example content"
    assert document.source == "example.pdf"
    assert document.page == 2
    assert document.chunk_index == 0


def test_document_rejects_empty_content():
    with pytest.raises(ValidationError):
        Document(
            content="",
            source="example.txt",
            file_type="txt",
        )


def test_document_rejects_invalid_page_and_chunk_index():
    with pytest.raises(ValidationError):
        Document(
            content="Example",
            source="example.pdf",
            file_type="pdf",
            page=0,
        )

    with pytest.raises(ValidationError):
        Document(
            content="Example",
            source="example.txt",
            file_type="txt",
            chunk_index=-1,
        )


def test_citation_accepts_source_without_page():
    citation = Citation(source="example.txt")

    assert citation.source == "example.txt"
    assert citation.page is None


def test_citation_rejects_invalid_page():
    with pytest.raises(ValidationError):
        Citation(source="example.pdf", page=0)


def test_qa_response_defaults():
    response = QAResponse(answer="Example answer")

    assert response.citations == []
    assert response.abstained is False


def test_qa_response_accepts_citations_and_abstention():
    response = QAResponse(
        answer="Example answer",
        citations=[Citation(source="example.pdf", page=2)],
        abstained=True,
    )

    assert len(response.citations) == 1
    assert response.citations[0].page == 2
    assert response.abstained is True
