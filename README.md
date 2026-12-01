# Document Q&A RAG

A local document question-answering application built with Python, Ollama, and ChromaDB.

The application uses Retrieval-Augmented Generation (RAG) to answer questions based on the contents of user-provided documents. It extracts and preprocesses document text, splits it into chunks, generates embeddings, and retrieves relevant passages to provide context to a local language model.

Answers are returned as structured Pydantic models with source citations. When the available documents do not contain sufficient information, the application is designed to abstain rather than invent an answer.

## Project status

The core ingestion, preprocessing, chunking, embedding, vector storage, retrieval, and question-answering pipeline is implemented. Unit and integration tests are included.

## Technology stack

- **Python 3.14+** – application implementation
- **Ollama** – local embedding and language models
- **nomic-embed-text** – text embeddings
- **Qwen3:8b** – answer generation
- **ChromaDB** – persistent vector storage
- **Pydantic** – structured data and response validation
- **pytest** – automated testing
- **Ruff** – linting and formatting
- **uv** – dependency and environment management

## Prerequisites

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) installed and running


## Architecture overview

The application has two main workflows:

### Indexing

1. Discover supported PDF, TXT, and DOCX files.
2. Extract and normalize their text.
3. Split the text into overlapping chunks while preserving source metadata.
4. Generate embeddings with the local Ollama embedding model.
5. Store chunks, embeddings, and metadata in a persistent ChromaDB collection.

### Question answering

1. Embed the user's question.
2. Retrieve the most relevant chunks from ChromaDB.
3. Build a context-grounded prompt from the retrieved chunks.
4. Generate a structured answer using a local Ollama language model.
5. Validate citations against the retrieved source metadata.

The main components are separated into ingestion, chunking, embeddings, vector storage, retrieval, generation, indexing, and pipeline modules under `src/document_qa/`.

## Documentation

- [Architecture](docs/architecture.md) – detailed architecture, components, and workflow diagram.
- [Usage guide](docs/usage.md) – installation, indexing documents, and asking questions.

## Tests

Run the unit tests:
```powershell
uv run pytest tests/unit
```

Run the integration tests:
```powershell
uv run pytest tests/integration
```
Integration tests require a running Ollama instance and the models listed in the [Usage Guide](docs/usage.md).


Run the full test suite with coverage:
```powershell
uv run pytest --cov=document_qa --cov-report=term-missing
```

Run Ruff checks:
```powershell
uv run ruff check .
uv run ruff format --check .
```


