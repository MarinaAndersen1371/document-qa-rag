from pathlib import Path

import pymupdf
import pytest
from docx import Document as DocxDocument

from document_qa.ingestion.loaders import load_document, load_docx, load_pdf, load_txt


def test_load_txt_returns_document_with_content_and_metadata(
    tmp_path: Path,
):
    file_path = tmp_path / "example.txt"
    file_path.write_text("Example document content.", encoding="utf-8")

    documents = load_txt(file_path)

    assert len(documents) == 1
    assert documents[0].content == "Example document content."
    assert documents[0].source == "example.txt"
    assert documents[0].file_type == "txt"
    assert documents[0].page is None


def test_load_txt_returns_empty_list_for_empty_file(tmp_path: Path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    assert load_txt(file_path) == []


def test_load_pdf_returns_one_document_per_page(tmp_path: Path):
    file_path = tmp_path / "example.pdf"

    with pymupdf.open() as pdf:
        first_page = pdf.new_page()
        first_page.insert_text((72, 72), "First page content.")

        second_page = pdf.new_page()
        second_page.insert_text((72, 72), "Second page content.")

        pdf.save(file_path)

    documents = load_pdf(file_path)

    assert len(documents) == 2
    assert documents[0].content == "First page content."
    assert documents[0].page == 1
    assert documents[1].content == "Second page content."
    assert documents[1].page == 2
    assert all(document.source == "example.pdf" for document in documents)
    assert all(document.file_type == "pdf" for document in documents)


def test_load_pdf_skips_pages_without_text(tmp_path: Path):
    file_path = tmp_path / "partially_empty.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Page with text.")
        pdf.new_page()

        pdf.save(file_path)

    documents = load_pdf(file_path)

    assert len(documents) == 1
    assert documents[0].content == "Page with text."
    assert documents[0].page == 1


def test_load_docx_extracts_nonempty_paragraphs(tmp_path: Path):
    file_path = tmp_path / "example.docx"

    word_document = DocxDocument()
    word_document.add_paragraph("First paragraph.")
    word_document.add_paragraph("")
    word_document.add_paragraph("Second paragraph.")
    word_document.save(file_path)

    documents = load_docx(file_path)

    assert len(documents) == 1
    assert documents[0].content == "First paragraph.\nSecond paragraph."
    assert documents[0].source == "example.docx"
    assert documents[0].file_type == "docx"
    assert documents[0].page is None


def test_load_docx_returns_empty_list_for_empty_document(tmp_path: Path):
    file_path = tmp_path / "empty.docx"

    DocxDocument().save(file_path)

    assert load_docx(file_path) == []


def test_load_document_dispatches_txt_files(tmp_path: Path):
    file_path = tmp_path / "example.txt"
    file_path.write_text("Dispatcher test.", encoding="utf-8")

    documents = load_document(file_path)

    assert len(documents) == 1
    assert documents[0].content == "Dispatcher test."


def test_load_document_rejects_unsupported_extension(tmp_path: Path):
    file_path = tmp_path / "example.csv"
    file_path.write_text("some,data", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_document(file_path)


def test_load_document_rejects_missing_file(tmp_path: Path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        load_document(file_path)


def test_load_document_rejects_directory(tmp_path: Path):
    with pytest.raises(ValueError, match="Not a file"):
        load_document(tmp_path)
