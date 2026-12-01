from types import SimpleNamespace
from unittest.mock import patch

import pytest

from document_qa.generation.llm import OllamaLLM


def test_generate_returns_model_text():
    llm = OllamaLLM(model="qwen3:8b")

    mock_response = SimpleNamespace(
        message=SimpleNamespace(content="Generated answer.")
    )

    with patch(
        "document_qa.generation.llm.ollama.chat",
        return_value=mock_response,
    ) as mock_chat:
        result = llm.generate("What is the policy?")

    assert result == "Generated answer."
    mock_chat.assert_called_once()


def test_generate_rejects_empty_prompt():
    llm = OllamaLLM()

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        llm.generate("   ")


def test_generate_response_returns_structured_answer():
    llm = OllamaLLM(model="qwen3:8b")

    response_json = (
        '{"answer": "MFA is mandatory outside the corporate network.", '
        '"citations": [{"source": "security.txt"}], '
        '"abstained": false}'
    )

    mock_response = SimpleNamespace(message=SimpleNamespace(content=response_json))

    with patch(
        "document_qa.generation.llm.ollama.chat",
        return_value=mock_response,
    ) as mock_chat:
        result = llm.generate_response("When is MFA mandatory?")

    assert result.answer == ("MFA is mandatory outside the corporate network.")
    assert result.citations[0].source == "security.txt"
    assert result.abstained is False

    call_kwargs = mock_chat.call_args.kwargs
    assert call_kwargs["model"] == "qwen3:8b"
    assert "format" in call_kwargs


def test_generate_response_detects_abstention():
    llm = OllamaLLM()

    response_json = (
        '{"answer": "The answer is not available in the provided documents.", '
        '"citations": [], '
        '"abstained": false}'
    )

    mock_response = SimpleNamespace(message=SimpleNamespace(content=response_json))

    with patch(
        "document_qa.generation.llm.ollama.chat",
        return_value=mock_response,
    ):
        result = llm.generate_response("What is the marketing budget?")

    assert result.abstained is True


def test_generate_response_rejects_empty_prompt():
    llm = OllamaLLM()

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        llm.generate_response("")


def test_generate_response_rejects_invalid_json():
    llm = OllamaLLM()

    mock_response = SimpleNamespace(
        message=SimpleNamespace(content="This is not valid JSON.")
    )

    with (
        patch(
            "document_qa.generation.llm.ollama.chat",
            return_value=mock_response,
        ),
        pytest.raises(ValueError),
    ):
        llm.generate_response("Answer this question.")
