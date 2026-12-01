from pydantic import BaseModel, Field


class Document(BaseModel):
    """Standardized representation of an extracted document."""

    content: str = Field(min_length=1)
    source: str = Field(min_length=1)
    file_type: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    chunk_index: int | None = Field(default=None, ge=0)


class Citation(BaseModel):
    """A source reference supporting an answer."""

    source: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)


class QAResponse(BaseModel):
    """Structured response from the document question-answering pipeline."""

    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
