from pathlib import Path

from document_qa.chunking.splitter import split_document
from document_qa.ingestion.loaders import load_document
from document_qa.ingestion.processor import preprocess_document

DOCUMENTS_DIR = Path("data/documents")


def main() -> None:
    for file_path in sorted(DOCUMENTS_DIR.iterdir()):
        documents = load_document(file_path)

        print(f"\nDocument: {file_path.name}")

        for document in documents:
            cleaned = preprocess_document(document)
            chunks = split_document(cleaned)

            print(f"Original characters: {len(cleaned.content)}")
            print(f"Number of chunks: {len(chunks)}")

            for chunk_index, chunk in enumerate(chunks):
                print(
                    f"Chunk {chunk_index + 1}: "
                    f"{len(chunk.content)} characters | "
                    f"Source: {chunk.source} | "
                    f"Page: {chunk.page} | "
                    f"Chunk index: {chunk.chunk_index}"
                )

            # reconstructed = "".join(chunk.content for chunk in chunks)
            print(
                "Metadata preserved:",
                all(
                    chunk.source == document.source and chunk.chunk_index == index
                    for index, chunk in enumerate(chunks)
                ),
            )


if __name__ == "__main__":
    main()
