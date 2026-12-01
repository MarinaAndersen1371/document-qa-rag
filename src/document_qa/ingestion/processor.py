import re

from document_qa.models import Document


def normalize_text(text: str) -> str:
    """Normalize whitespace and remove unwanted control characters."""

    # Normalize Windows and old Mac line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove control characters while preserving newlines and tabs.
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Remove unnecessary spaces around line breaks.
    text = re.sub(r" *\n *", "\n", text)

    # Limit consecutive blank lines to a maximum of two.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def preprocess_document(document: Document) -> Document:
    """Return a document containing normalized text."""

    cleaned_content = normalize_text(document.content)

    return document.model_copy(update={"content": cleaned_content})
