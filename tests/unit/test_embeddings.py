from unittest.mock import patch

import pytest

from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings


def test_embed_text_rejects_empty_text():
    embeddings = OllamaEmbeddings()

    with pytest.raises(ValueError, match="Text cannot be empty"):
        embeddings.embed_text("   ")


def test_embed_documents_returns_empty_list_for_empty_input():
    embeddings = OllamaEmbeddings()

    with patch("document_qa.embeddings.ollama_embeddings.ollama.embed") as mock_embed:
        result = embeddings.embed_documents([])

    assert result == []
    mock_embed.assert_not_called()


def test_embed_documents_rejects_empty_strings():
    embeddings = OllamaEmbeddings()

    with pytest.raises(
        ValueError,
        match="Texts cannot contain empty strings",
    ):
        embeddings.embed_documents(["Valid text", "   "])
