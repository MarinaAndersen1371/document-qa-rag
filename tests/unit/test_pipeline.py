from unittest.mock import Mock

import pytest

from document_qa.models import Citation, QAResponse
from document_qa.pipeline import DocumentQAPipeline


@pytest.fixture
def retriever():
    return Mock()


@pytest.fixture
def llm():
    return Mock()


@pytest.fixture
def pipeline(retriever, llm):
    return DocumentQAPipeline(
        retriever=retriever,
        llm=llm,
    )


def test_pipeline_rejects_nonpositive_top_k(retriever, llm):
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        DocumentQAPipeline(
            retriever=retriever,
            llm=llm,
            top_k=0,
        )


def test_ask_rejects_empty_question(pipeline):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        pipeline.ask("   ")


def test_ask_returns_abstention_when_no_chunks_are_retrieved(
    pipeline,
    retriever,
    llm,
):
    retriever.search.return_value = []

    response = pipeline.ask("What is the marketing budget?")

    assert response.abstained is True
    assert response.citations == []
    llm.generate_response.assert_not_called()


def test_ask_filters_unretrieved_citations_and_uses_actual_pages(
    pipeline,
    retriever,
    llm,
):
    retriever.search.return_value = [
        {
            "content": "MFA is mandatory.",
            "metadata": {"source": "security.pdf", "page": 1},
            "distance": 0.1,
        },
        {
            "content": "MFA applies outside the network.",
            "metadata": {"source": "security.pdf", "page": 2},
            "distance": 0.2,
        },
    ]

    llm.generate_response.return_value = QAResponse(
        answer="MFA is mandatory outside the network.",
        citations=[
            Citation(source="security.pdf", page=99),
            Citation(source="unknown.pdf", page=1),
        ],
    )

    response = pipeline.ask("When is MFA mandatory?")

    assert response.citations == [
        Citation(source="security.pdf", page=1),
        Citation(source="security.pdf", page=2),
    ]


def test_ask_preserves_citation_without_page_number(
    pipeline,
    retriever,
    llm,
):
    retriever.search.return_value = [
        {
            "content": "MFA is mandatory.",
            "metadata": {"source": "security.txt"},
            "distance": 0.1,
        },
    ]

    llm.generate_response.return_value = QAResponse(
        answer="MFA is mandatory.",
        citations=[Citation(source="security.txt")],
    )

    response = pipeline.ask("When is MFA mandatory?")

    assert response.citations == [
        Citation(source="security.txt", page=None),
    ]
