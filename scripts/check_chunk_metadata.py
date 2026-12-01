from document_qa.models import Document
from document_qa.vectorstore.metadata import build_chunk_metadata

chunk = Document(
    content="Example chunk content",
    source="it_security_policy.txt",
    file_type="txt",
    chunk_index=1,
)

print(build_chunk_metadata(chunk))
