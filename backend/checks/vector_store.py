from gpthub.rag.ingestion.loaders import load_document
from gpthub.rag.ingestion.chunking import chunk_document
from gpthub.embeddings.model import EmbeddingModel
from gpthub.rag.storage.qdrant import VectorStore


# Загружаем документ
document = load_document("data/example.py")

# Разбиваем на чанки
chunks = chunk_document(
    document,
    chunk_size=100,
    overlap=10,
)

print("Document:", document.filename)
print("Chunks:", len(chunks))


# Загружаем embedding-модель
model = EmbeddingModel()

# Векторизуем чанки
vectors = model.embed_chunks(chunks)

print("Vectors shape:", vectors.shape)


# Создаём локальную векторную БД
store = VectorStore(
    dimension=model.dimension,
)

try:
    # Добавляем чанки
    store.add_chunks(chunks, vectors)

    print("\nStored chunks:", store.count())

    assert store.count() == len(chunks)

    # Проверяем повторное добавление
    store.add_chunks(chunks, vectors)

    assert store.count() == len(chunks)

    # Формируем запрос
    query = "Функция возведения числа в квадрат"

    query_vector = model.embed_query(query)

    # Поиск
    results = store.search(
        query_vector,
        top_k=3,
    )

    print("\nQuery:", query)
    print("\nSearch results:")

    assert len(results) == min(3, len(chunks))

    for rank, result in enumerate(results, start=1):
        payload = result.payload or {}

        print(f"\nRank: {rank}")
        print(f"Score: {result.score:.4f}")
        print(f"Text:\n{payload.get('text')}")
        print(f"Metadata: {payload.get('metadata')}")

    # Проверяем порядок результатов
    assert all(a.score >= b.score for a, b in zip(results, results[1:]))

    # Проверяем фильтрацию
    filtered = store.search(
        query_vector,
        document_id=document.id,
    )

    assert len(filtered) > 0

    assert all(
        (result.payload or {}).get("document_id") == document.id for result in filtered
    )

    # Проверяем удаление
    store.delete_document(document.id)

    assert store.count() == 0

    print("\nВсе технические проверки пройдены!")

finally:
    store.close()
