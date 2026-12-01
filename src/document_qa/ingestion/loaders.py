from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

from document_qa.models import Document

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def load_pdf(file_path: Path) -> list[Document]:
    """Extract text from a PDF, preserving page numbers."""
    documents = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text().strip()

            if content:
                documents.append(
                    Document(
                        content=content,
                        source=file_path.name,
                        file_type="pdf",
                        page=page_number,
                    )
                )

    return documents


def load_txt(file_path: Path) -> list[Document]:
    """Extract text from a UTF-8 text file."""
    content = file_path.read_text(encoding="utf-8").strip()

    if not content:
        return []

    return [
        Document(
            content=content,
            source=file_path.name,
            file_type="txt",
        )
    ]


def load_docx(file_path: Path) -> list[Document]:
    """Extract paragraphs from a Word document."""
    word_document = DocxDocument(file_path)

    content = "\n".join(
        paragraph.text
        for paragraph in word_document.paragraphs
        if paragraph.text.strip()
    ).strip()

    if not content:
        return []

    return [
        Document(
            content=content,
            source=file_path.name,
            file_type="docx",
        )
    ]


def load_document(file_path: Path) -> list[Document]:
    """Load a supported document using its file extension."""
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    if not file_path.is_file():
        raise ValueError(f"Not a file: {file_path}")

    extension = file_path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {extension}")

    if extension == ".pdf":
        return load_pdf(file_path)

    if extension == ".txt":
        return load_txt(file_path)

    if extension == ".docx":
        return load_docx(file_path)

    raise ValueError(f"Unsupported file format: {extension}")
