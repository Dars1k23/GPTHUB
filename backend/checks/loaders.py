from gpthub.rag.ingestion.loaders import load_document

document = load_document("data/test.txt")

print("ID:", document.id)
print("Filename:", document.filename)
print("Type:", document.file_type)
print("Encoding:", document.encoding)
print("Hash:", document.content_hash)
print("Metadata:", document.metadata)
print("Content:", document.content[:500])
