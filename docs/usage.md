# Usage Guide

This guide explains how to set up and use the Document Q&A RAG application locally.

## Prerequisites

Before running the application, make sure you have installed:

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/)

The application uses two local Ollama models:

- `nomic-embed-text` for generating document and query embeddings.
- `qwen3:8b` for generating question-answering responses.

## Installation

Clone the repository and navigate to the project directory:

```powershell
git clone https://github.com/MarinaAndersen1371/document-qa-rag.git
cd document-qa-rag
```

Install the project dependencies:

```powershell
uv sync
```

Download the required Ollama models:

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:8b
```

Make sure Ollama is running before using the application.


## Indexing documents

The application can index PDF, TXT, and DOCX files stored in a directory.

The `DocumentIndexer` class coordinates document discovery, text extraction, preprocessing, chunking, embedding generation, and vector storage.


### Example

The following example indexes all supported documents in `data/documents/`:

```python
from pathlib import Path

from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.indexing import DocumentIndexer
from document_qa.vectorstore.chroma_store import ChromaStore

embedding_model = OllamaEmbeddings()
vector_store = ChromaStore()

indexer = DocumentIndexer(
    embedding_model=embedding_model,
    vector_store=vector_store,
)

indexed_count = indexer.index_directory(Path("data/documents"))

print(f"Indexed {indexed_count} chunks.")
```

The application uses the default chunking configuration:
- Chunk size: 500 characters
- Chunk overlap: 100 characters
The generated embeddings and document chunks are stored in the persistent ChromaDB collection.



## Asking questions

After indexing the documents, you can use the `DocumentQAPipeline` to ask questions about their contents.

The pipeline retrieves relevant document chunks, builds a context-grounded prompt, and generates a structured answer using the local Ollama language model.

### Example

```python
from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.generation.llm import OllamaLLM
from document_qa.pipeline import DocumentQAPipeline
from document_qa.retrieval.retriever import Retriever
from document_qa.vectorstore.chroma_store import ChromaStore

embedding_model = OllamaEmbeddings()
vector_store = ChromaStore()

retriever = Retriever(
    embedding_model=embedding_model,
    vector_store=vector_store,
)

llm = OllamaLLM()

qa_pipeline = DocumentQAPipeline(
    retriever=retriever,
    llm=llm,
)

response = qa_pipeline.ask("When is multi-factor authentication mandatory?")

print("Answer:", response.answer)
print("Abstained:", response.abstained)

for citation in response.citations:
    print(f"Source: {citation.source}, Page: {citation.page}")
```

The example uses the default retrieval setting of three chunks (`top_k=3`).


### Understanding the response

The pipeline returns a Pydantic `QAResponse` object containing:

- `answer`: The generated answer.
- `citations`: A list of source citations, including source filenames and page numbers when available.
- `abstained`: Indicates whether the application abstained from answering.

If the retrieved information is insufficient, the application can return an abstention response instead of providing an unsupported answer.

**Note:** Documents must be indexed before asking questions. The indexing and question-answering examples use the same persistent ChromaDB collection.
