from gpthub.rag.ingestion.loaders import load_document
from gpthub.rag.ingestion.chunking import chunk_document


document = load_document("data/example.py")

CHUNK_SIZE = 100
OVERLAP = 10

for strategy in [
    "fixed_size",
    "recursive",
    "structural",
    "auto",
]:
    print(f"\n{'=' * 50}")
    print(f"Strategy: {strategy}")
    print("=" * 50)

    chunks = chunk_document(
        document,
        chunk_size=CHUNK_SIZE,
        overlap=OVERLAP,
        strategy=strategy,
    )

    for chunk in chunks:
        start = chunk.metadata["start"]
        end = chunk.metadata["end"]

        print(f"\nChunk {chunk.index}")
        print(f"Length: {len(chunk.text)}")
        print(f"Position: {start}:{end}")
        print(f"Strategy: {chunk.metadata['strategy']}")
        print(repr(chunk.text))

        assert 0 < len(chunk.text) <= CHUNK_SIZE
        assert chunk.text == document.content[start:end]
        assert chunk.document_id == document.id

    assert chunks[0].metadata["start"] == 0
    assert chunks[-1].metadata["end"] == len(document.content)

    for previous, current in zip(chunks, chunks[1:]):
        assert current.metadata["start"] <= previous.metadata["end"]
        assert current.metadata["end"] > previous.metadata["end"]

    print(f"\nTotal chunks: {len(chunks)}")

print("\nВсе проверки пройдены!")
