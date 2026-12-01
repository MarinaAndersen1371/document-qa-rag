from pathlib import Path

from document_qa.ingestion.loaders import load_document

DOCUMENTS_DIR = Path("data/documents")


def main() -> None:
    for file_path in sorted(DOCUMENTS_DIR.iterdir()):
        documents = load_document(file_path)

        print(f"\nFile: {file_path.name}")
        print(f"Extracted objects: {len(documents)}")

        for document in documents:
            print(f"Source: {document.source}")
            print(f"Type: {document.file_type}")
            print(f"Page: {document.page}")
            print(f"Characters: {len(document.content)}")
            print(f"Preview: {document.content[:100]!r}")


if __name__ == "__main__":
    main()
