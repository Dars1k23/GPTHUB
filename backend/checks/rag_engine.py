from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from gpthub.embeddings.model import EmbeddingModel
from gpthub.rag.retrieval.tokenizer import LexicalTokenizer
from gpthub.rag.storage.vocabulary import Vocabulary
from gpthub.rag.retrieval.bm25 import BM25Encoder, BM25Config
from gpthub.rag.storage.qdrant import VectorStore
from gpthub.rag.retrieval.reranker import QwenReranker, RerankerConfig
from gpthub.rag.context_builder import ContextBuilder, ContextConfig
from gpthub.rag.engine import RAGEngine, RAGConfig


DOCUMENTS = {
    "python.txt": (
        "Python — высокоуровневый язык программирования. "
        "Он поддерживает объектно-ориентированное "
        "и функциональное программирование."
    ),
    "gradient.txt": (
        "Градиентный спуск — метод оптимизации. "
        "Параметры модели обновляются в направлении, "
        "противоположном градиенту функции потерь."
    ),
    "bm25.txt": (
        "BM25 — алгоритм лексического поиска. "
        "Он учитывает частоту термина, IDF "
        "и нормализацию длины документа."
    ),
    "example.py": (
        "def calculate_mean(values):\n    return sum(values) / len(values)\n"
    ),
    "math.txt": ("Производная функции x² равна 2x. Интеграл функции 2x равен x² + C."),
    "database.txt": (
        "Qdrant — векторная база данных. "
        "Она поддерживает dense и sparse vectors, "
        "фильтрацию и гибридный поиск."
    ),
}


QUERIES = [
    (
        "Какой язык используется для программирования?",
        "python.txt",
    ),
    (
        "Как минимизировать функцию потерь?",
        "gradient.txt",
    ),
    (
        "Как BM25 учитывает частоту слов?",
        "bm25.txt",
    ),
    (
        "calculate_mean",
        "example.py",
    ),
    (
        "Чему равна производная x²?",
        "math.txt",
    ),
    (
        "Какая база поддерживает гибридный поиск?",
        "database.txt",
    ),
]


def main():

    total_start = perf_counter()

    print("\n=== RAG ENGINE INTEGRATION TEST ===")

    with TemporaryDirectory() as directory:
        root = Path(directory)

        print("\n[1] Инициализация компонентов")

        embedding = EmbeddingModel()

        tokenizer = LexicalTokenizer()

        with Vocabulary() as vocabulary:
            bm25 = BM25Encoder(
                tokenizer=tokenizer,
                vocabulary=vocabulary,
                config=BM25Config(avgdl=30.0),
            )

            reranker = QwenReranker(
                config=RerankerConfig(
                    batch_size=4,
                    max_length=1024,
                ),
            )

            # Пока используем токенизатор Qwen Embedding
            # для проверки механизма подсчёта бюджета.

            context_builder = ContextBuilder(
                tokenizer=embedding.model.tokenizer,
                config=ContextConfig(
                    max_context_tokens=1024,
                ),
            )

            with VectorStore(
                dimension=embedding.dimension,
                collection_name="rag_integration_test",
            ) as store:
                engine = RAGEngine(
                    embedding_model=embedding,
                    bm25_encoder=bm25,
                    vector_store=store,
                    reranker=reranker,
                    context_builder=context_builder,
                    config=RAGConfig(
                        chunk_size=128,
                        overlap=16,
                        parent_size=256,
                        hierarchical=True,
                        candidate_k=20,
                        retrieval_k=10,
                        reranker_k=5,
                    ),
                )

                print("\n[2] Индексация документов")

                document_ids = {}

                for filename, content in DOCUMENTS.items():
                    path = root / filename

                    path.write_text(
                        content,
                        encoding="utf-8",
                    )

                    result = engine.index_file(path)

                    assert not result.skipped
                    assert result.chunk_count > 0

                    document_ids[filename] = result.document_id

                    print(
                        f"{filename}: "
                        f"{result.chunk_count} chunks, "
                        f"{result.timings['total']:.3f}s"
                    )

                assert len(engine.list_documents()) == 6

                initial_count = store.count()

                print("\n[3] Проверка дубликатов")

                duplicate = engine.index_file(root / "python.txt")

                assert duplicate.skipped

                assert duplicate.document_id == document_ids["python.txt"]

                assert store.count() == initial_count

                print("OK")

                print("\n[4] Гибридный поиск и реранжирование")

                hits = 0
                reciprocal_ranks = []

                for query, expected in QUERIES:
                    result = engine.search(
                        query=query,
                        top_k=5,
                    )

                    assert result.reranked
                    assert result.context.strip()
                    assert result.token_count <= 1024

                    filenames = []

                    print(f"\nQuery: {query}")

                    for item in result.reranked:
                        payload = item.point.payload or {}

                        metadata = payload.get("metadata", {})

                        filename = metadata.get("source", "")

                        filenames.append(filename)

                        print(
                            f"  {item.rank}. {filename} score={item.reranker_score:.4f}"
                        )

                    if filenames[0] == expected:
                        hits += 1

                    if expected in filenames:
                        rank = filenames.index(expected) + 1

                        reciprocal_ranks.append(1 / rank)

                    else:
                        reciprocal_ranks.append(0.0)

                    print(f"Expected: {expected}")

                    print(f"Context tokens: {result.token_count}")

                    print("Timings:")

                    for stage, seconds in result.timings.items():
                        print(f"  {stage}: {seconds * 1000:.2f} ms")

                print("\n[5] Фильтрация по документу")

                filtered = engine.search(
                    query="Python",
                    document_id=document_ids["python.txt"],
                )

                assert filtered.reranked

                for item in filtered.reranked:
                    payload = item.point.payload or {}

                    assert payload["document_id"] == document_ids["python.txt"]

                print("OK")

                print("\n[6] Повторная индексация")

                old_id = document_ids["python.txt"]

                path = root / "python.txt"

                path.write_text(
                    "Python поддерживает асинхронное программирование через asyncio.",
                    encoding="utf-8",
                )

                updated = engine.index_file(path)

                assert not updated.skipped
                assert updated.document_id != old_id

                old_results = engine.search(
                    query="Python",
                    document_id=old_id,
                )

                assert not old_results.reranked

                new_results = engine.search(
                    query="asyncio",
                    document_id=updated.document_id,
                )

                assert new_results.reranked

                assert len(engine.list_documents()) == 6

                print("OK")

                print("\n[7] Удаление документа")

                deleted = engine.delete_document(document_ids["math.txt"])

                assert deleted

                assert len(engine.list_documents()) == 5

                deleted_results = engine.search(
                    query="Производная",
                    document_id=document_ids["math.txt"],
                )

                assert not deleted_results.reranked

                print("OK")

                print("\n[8] Статистика движка")

                for key, value in engine.stats().items():
                    print(f"{key}: {value}")

                print("\n=== RETRIEVAL QUALITY ===")

                print(f"Accuracy@1: {hits / len(QUERIES):.4f}")

                print(f"MRR@5: {sum(reciprocal_ranks) / len(QUERIES):.4f}")

                print(f"Correct top-1: {hits}/{len(QUERIES)}")

                print("\nAll technical checks passed.")

    print(f"\nTotal time: {perf_counter() - total_start:.2f}s")


if __name__ == "__main__":
    main()
