from document_qa.vectorstore.chroma_store import ChromaStore

store = ChromaStore(collection_name="test_index_directory_collection")

print("Before deletion:", store.count())

store.delete_by_source("employee_handbook.pdf")

print("After deletion:", store.count())

remaining_records = store.collection.get(include=["metadatas"])

remaining_sources = sorted(
    {metadata["source"] for metadata in remaining_records["metadatas"]}
)

print("Remaining sources:", remaining_sources)
