def build_rag_prompt(question: str, context: str) -> str:
    """Build a prompt that grounds answers in retrieved document context."""

    if not question.strip():
        raise ValueError("Question cannot be empty")

    if not context.strip():
        raise ValueError("Context cannot be empty")

    return f"""
You are a document question-answering assistant.

Answer the user's question using only the information provided
in the document context below.

Rules:
- Do not use external knowledge.
- Do not invent facts or make unsupported assumptions.
- If the context does not contain enough information to answer,
  clearly state that the answer is not available in the provided documents.
- Cite the source of each factual claim using the source information
  included in the context.
- If multiple documents support the answer, cite all relevant sources.
- Be concise and directly answer the question.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
""".strip()
