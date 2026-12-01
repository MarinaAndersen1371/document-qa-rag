import pytest

from document_qa.generation.prompts import build_rag_prompt


def test_build_rag_prompt_includes_question_and_context():
    question = "When is MFA mandatory?"
    context = "MFA is mandatory outside the corporate network."

    prompt = build_rag_prompt(question, context)

    assert question in prompt
    assert context in prompt


def test_build_rag_prompt_includes_grounding_instructions():
    prompt = build_rag_prompt(
        question="What is the password policy?",
        context="Passwords must contain at least 14 characters.",
    )

    assert "Do not use external knowledge." in prompt
    assert "Do not invent facts" in prompt
    assert "cite the source" in prompt.lower()
    assert "not available in the provided documents" in prompt


def test_build_rag_prompt_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        build_rag_prompt(
            question="   ",
            context="Some document context.",
        )


def test_build_rag_prompt_rejects_empty_context():
    with pytest.raises(ValueError, match="Context cannot be empty"):
        build_rag_prompt(
            question="What is the password policy?",
            context="   ",
        )
