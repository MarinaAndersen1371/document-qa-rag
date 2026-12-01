import ollama

from document_qa.models import QAResponse


class OllamaLLM:
    """Generate answers using a local Ollama language model."""

    def __init__(self, model: str = "qwen3:8b") -> None:
        self.model = model

    def generate(self, prompt: str) -> str:
        """Generate a text response from a prompt."""

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            think=False,
        )

        return response.message.content

    def generate_response(self, prompt: str) -> QAResponse:
        """Generate and validate a structured question-answering response."""

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            format=QAResponse.model_json_schema(),
            think=False,
        )

        result = QAResponse.model_validate_json(response.message.content)

        abstention_phrases = (
            "not available in the provided documents",
            "do not contain information",
            "does not contain information",
            "insufficient information",
        )

        is_abstained = any(
            phrase in result.answer.lower() for phrase in abstention_phrases
        )

        return result.model_copy(update={"abstained": is_abstained})
