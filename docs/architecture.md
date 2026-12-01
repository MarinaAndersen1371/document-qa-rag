# Architecture

## Overview

Document Q&A RAG is a local Retrieval-Augmented Generation (RAG) application designed to answer questions using information extracted from user-provided documents.

The architecture is divided into two main workflows:

1. **Document indexing** – processes documents, generates embeddings, and stores them in a vector database.
2. **Question answering** – retrieves relevant document chunks and uses a local language model to generate answers grounded in the retrieved information.

The application uses a modular architecture, with separate components for ingestion, preprocessing, chunking, embeddings, vector storage, retrieval, and generation.


## 1. Document indexing workflow

The indexing workflow prepares documents for semantic search.

It consists of the following stages:

1. **Document discovery:** Finds supported PDF, TXT, and DOCX files in the specified directory.
2. **Text extraction:** Extracts text from each document while preserving source information and PDF page numbers.
3. **Preprocessing:** Normalizes whitespace and removes unwanted control characters.
4. **Chunking:** Splits document text into smaller, overlapping chunks. Each chunk retains its source metadata and chunk index.
5. **Embedding generation:** Uses the local Ollama embedding model (`nomic-embed-text`) to convert chunks into numerical vectors.
6. **Vector storage:** Stores the chunks, embeddings, and metadata in a persistent ChromaDB collection.

The indexing process is orchestrated by `DocumentIndexer` in `src/document_qa/indexing.py`.

**Default chunking configuration:**
- Chunk size: 500 characters
- Chunk overlap: 100 characters

The vector database is persisted locally in `data/chroma_db/`.


## 2. Question-answering workflow

The question-answering workflow retrieves relevant information from the indexed documents and generates an answer using a local language model.

It consists of the following stages:

1. **Query embedding:** Converts the user's question into a numerical vector using the same Ollama embedding model used during indexing.
2. **Semantic retrieval:** Searches the ChromaDB collection for the most relevant document chunks using vector similarity.
3. **Context construction:** Formats the retrieved chunks and their source information into a context string.
4. **Prompt construction:** Combines the user's question with the retrieved context and instructions to answer using only the provided documents.
5. **Answer generation:** Sends the prompt to the local Ollama language model (`qwen3:8b`).
6. **Structured output validation:** Uses Pydantic to validate the generated answer and its citation structure.
7. **Citation validation:** Checks generated citations against the metadata of the retrieved chunks to prevent unsupported source references.

The workflow is orchestrated by `DocumentQAPipeline` in `src/document_qa/pipeline.py`.

If retrieval returns no relevant chunks, the pipeline returns an abstention response without calling the language model. The application also supports abstaining when the retrieved context does not contain sufficient information to answer the question.


## 3. Main components

| Component | Module | Responsibility |
|---|---|---|
| Document models | `models.py` | Defines document and question-answering data structures using Pydantic |
| Ingestion | `ingestion/` | Loads PDF, TXT, and DOCX files and normalizes extracted text |
| Chunking | `chunking/` | Splits documents into overlapping chunks |
| Embeddings | `embeddings/` | Generates vectors using Ollama |
| Vector storage | `vectorstore/` | Stores and manages document chunks in ChromaDB |
| Retrieval | `retrieval/` | Finds relevant chunks using semantic similarity |
| Generation | `generation/` | Builds context and prompts and generates structured answers |
| Indexing | `indexing.py` | Coordinates the document indexing workflow |
| QA pipeline | `pipeline.py` | Coordinates retrieval and answer generation |

### Design principles

- **Local execution:** Document processing, embeddings, vector storage, and language-model inference run locally.
- **Modularity:** Each component has a clearly defined responsibility.
- **Separation of concerns:** Document indexing and question answering are separate workflows.
- **Structured data:** Pydantic models provide validation for application data and generated responses.
- **Source traceability:** Retrieved chunks retain source metadata, allowing citations to be checked against the indexed documents.


## 4. Architecture diagram

The diagram below illustrates the two main workflows and how the application components interact.

```mermaid
flowchart TD
    subgraph Indexing["Document Indexing"]
        A["PDF / TXT / DOCX"] --> B["Document Discovery & Loading"]
        B --> C["Text Preprocessing"]
        C --> D["Document Chunking"]
        D --> E["Ollama Embeddings"]
        E --> F[("ChromaDB")]
    end

    subgraph QA["Question Answering"]
        G["User Question"] --> H["Ollama Query Embedding"]
        H --> I["Semantic Retrieval"]
        F --> I
        I --> J["Context Construction"]
        J --> K["Prompt Construction"]
        K --> L["Ollama LLM - Qwen"]
        L --> M["Pydantic Validation"]
        M --> N["Citation Validation"]
        N --> O["Structured Answer"]
    end
```

The indexing workflow stores document chunks and their embeddings in ChromaDB. The question-answering workflow uses the same collection to retrieve relevant context and generate a structured, source-grounded response.