from document_qa.ingestion.processor import normalize_text, preprocess_document
from document_qa.models import Document


def test_normalize_text_standardizes_line_endings_and_whitespace():
    text = "  First line.\r\n\r\nSecond\tline.  "

    assert normalize_text(text) == "First line.\n\nSecond line."


def test_normalize_text_removes_control_characters_and_extra_blank_lines():
    text = "First\x00 line.\n\n\n\nSecond line."

    assert normalize_text(text) == "First line.\n\nSecond line."


def test_preprocess_document_preserves_metadata():
    document = Document(
        content="  Example\r\ntext.  ",
        source="example.txt",
        file_type="txt",
        chunk_index=2,
    )

    processed = preprocess_document(document)

    assert processed.content == "Example\ntext."
    assert processed.source == document.source
    assert processed.file_type == document.file_type
    assert processed.page == document.page
    assert processed.chunk_index == document.chunk_index
    assert processed is not document
