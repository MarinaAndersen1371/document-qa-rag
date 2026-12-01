from document_qa.generation.context import build_context
from document_qa.generation.llm import OllamaLLM
from document_qa.generation.prompts import build_rag_prompt
from document_qa.models import Citation, QAResponse
from document_qa.retrieval.retriever import Retriever


class DocumentQAPipeline:
    """Orchestrate retrieval and structured answer generation."""

    def __init__(
        self,
        retriever: Retriever,
        llm: OllamaLLM,
        top_k: int = 3,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k

    def ask(self, question: str) -> QAResponse:
        """Retrieve relevant context and generate a structured answer."""

        if not question.strip():
            raise ValueError("Question cannot be empty")

        retrieved_chunks = self.retriever.search(
            query=question,
            n_results=self.top_k,
        )

        if not retrieved_chunks:
            return QAResponse(
                answer="The answer is not available in the provided documents.",
                citations=[],
                abstained=True,
            )

        context = build_context(retrieved_chunks)

        prompt = build_rag_prompt(
            question=question,
            context=context,
        )

        response = self.llm.generate_response(prompt)

        available_sources: dict[str, set[int | None]] = {}

        for chunk in retrieved_chunks:
            metadata = chunk["metadata"]
            source = metadata["source"]
            page = metadata.get("page")

            available_sources.setdefault(source, set()).add(page)

        validated_citations = []

        for citation in response.citations:
            if citation.source not in available_sources:
                continue

            pages = available_sources[citation.source]

            actual_pages = sorted(page for page in pages if page is not None)

            if actual_pages:
                for page in actual_pages:
                    validated_citations.append(
                        Citation(
                            source=citation.source,
                            page=page,
                        )
                    )
            else:
                validated_citations.append(
                    Citation(
                        source=citation.source,
                        page=None,
                    )
                )

        return response.model_copy(update={"citations": validated_citations})
