from document_qa.embeddings.ollama_embeddings import OllamaEmbeddings
from document_qa.generation.llm import OllamaLLM
from document_qa.pipeline import DocumentQAPipeline
from document_qa.retrieval.retriever import Retriever
from document_qa.vectorstore.chroma_store import ChromaStore


def test_pipeline_answers_question_from_indexed_documents():
    store = ChromaStore(collection_name="test_index_directory_collection")

    retriever = Retriever(
        embedding_model=OllamaEmbeddings(),
        vector_store=store,
    )

    llm = OllamaLLM(model="qwen3:8b")

    pipeline = DocumentQAPipeline(
        retriever=retriever,
        llm=llm,
        top_k=3,
    )

    response = pipeline.ask("When is multi-factor authentication mandatory?")

    print("Answer:", response.answer)
    print("Citations:", response.citations)
    print("Abstained:", response.abstained)

    assert response.answer
    assert not response.abstained
    assert response.citations
    assert all(
        citation.page is None
        for citation in response.citations
        if citation.source == "it_security_policy.txt"
    )


def test_pipeline_abstains_when_answer_is_not_in_documents():
    store = ChromaStore(collection_name="test_index_directory_collection")

    retriever = Retriever(
        embedding_model=OllamaEmbeddings(),
        vector_store=store,
    )

    pipeline = DocumentQAPipeline(
        retriever=retriever,
        llm=OllamaLLM(model="qwen3:8b"),
        top_k=3,
    )

    response = pipeline.ask("What is the company's annual marketing budget?")

    print("Answer:", response.answer)
    print("Citations:", response.citations)
    print("Abstained:", response.abstained)

    assert response.abstained
    assert not response.citations
