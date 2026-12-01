from document_qa.models import Document
from document_qa.vectorstore.ids import build_chunk_id

chunk = Document(
    content="Example chunk content",
    source="employee_handbook.pdf",
    file_type="pdf",
    page=1,
    chunk_index=0,
)

print(build_chunk_id(chunk))
print(build_chunk_id(chunk))
