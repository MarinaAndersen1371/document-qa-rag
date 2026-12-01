from pathlib import Path

from document_qa.ingestion.loaders import load_document
from document_qa.ingestion.processor import preprocess_document

DOCUMENTS_DIR = Path("data/documents")


def main() -> None:
    for file_path in sorted(DOCUMENTS_DIR.iterdir()):
        documents = load_document(file_path)

        print(f"\nDocument: {file_path.name}")

        for document in documents:
            cleaned = preprocess_document(document)

            print(f"Original characters: {len(document.content)}")
            print(f"Cleaned characters: {len(cleaned.content)}")
            print(f"Source preserved: {cleaned.source == document.source}")
            print(f"Page preserved: {cleaned.page == document.page}")
            print(f"Preview: {cleaned.content[:150]!r}")


if __name__ == "__main__":
    main()
