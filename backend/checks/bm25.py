import math

from collections import Counter
from dataclasses import replace
from time import perf_counter

from gpthub.rag.retrieval.tokenizer import LexicalTokenizer
from gpthub.rag.storage.vocabulary import Vocabulary

from gpthub.rag.retrieval.bm25 import (
    BM25Config,
    BM25Encoder,
    SparseVector,
)


# =========================================================
# SparseVector
# =========================================================

a = SparseVector(
    indices=[0, 2, 5, 8],
    values=[1.4, 0.8, 1.2, 0.5],
)

b = SparseVector(
    indices=[0, 3, 5],
    values=[2.1, 1.6, 0.9],
)

assert math.isclose(a.dot(b), 4.02)
assert math.isclose(a.dot(b), b.dot(a))

assert a.dot(SparseVector([], [])) == 0

vector = SparseVector.from_dict(
    {
        5: 1.0,
        0: 2.0,
        3: 0.0,
    }
)

assert vector.indices == [0, 5]
assert vector.values == [2.0, 1.0]

print("Sparse vector operations: OK")


# =========================================================
# Корпус документов
# =========================================================

documents = [
    "Python используется для программирования.",
    "Python Python Python",
    "Нейронные сети используются для машинного обучения.",
    "VectorStore хранит векторные представления.",
    "Функция get_embedding_dimension возвращает размерность эмбеддингов.",
    "Qdrant поддерживает dense и sparse vectors.",
    "Кошки являются домашними животными.",
    "CUDA_ERROR_OUT_OF_MEMORY возникает при нехватке видеопамяти.",
    "Дифференциальные уравнения описывают динамические системы.",
]


tokenizer = LexicalTokenizer()


with Vocabulary() as vocabulary:
    encoder = BM25Encoder(
        tokenizer,
        vocabulary,
    )

    # Оцениваем avgdl на тестовом корпусе.

    avgdl = encoder.estimate_avgdl(documents)

    config = replace(
        encoder.config,
        avgdl=avgdl,
    )

    encoder = BM25Encoder(
        tokenizer,
        vocabulary,
        config,
    )

    print("\nAverage document length:", avgdl)

    # =====================================================
    # Математические свойства BM25
    # =====================================================

    # При длине документа, равной avgdl,
    # и частоте 1 BM25-вес равен 1.
    # Используем целую тестовую длину.

    test_encoder = BM25Encoder(
        tokenizer,
        vocabulary,
        BM25Config(avgdl=10),
    )

    assert math.isclose(
        test_encoder.term_weight(1, 10),
        1.0,
    )

    # Рост частоты увеличивает вес.

    assert test_encoder.term_weight(2, 10) > test_encoder.term_weight(1, 10)

    # Рост частоты имеет эффект насыщения.

    w1 = test_encoder.term_weight(1, 10)
    w2 = test_encoder.term_weight(2, 10)
    w3 = test_encoder.term_weight(3, 10)

    assert w2 - w1 > w3 - w2

    # Длинный документ штрафуется
    # при одинаковой частоте термина.

    assert test_encoder.term_weight(1, 5) > test_encoder.term_weight(1, 20)

    # Верхняя граница веса.

    assert test_encoder.term_weight(1_000_000, 10) < test_encoder.config.k1 + 1

    # Редкие термины получают больший IDF.

    assert encoder.idf(100, 1) > encoder.idf(100, 50)

    print("BM25 mathematical properties: OK")

    # =====================================================
    # Индексация
    # =====================================================

    vectors = encoder.encode_documents(documents)

    assert len(vectors) == len(documents)

    assert all(not vector.is_empty for vector in vectors)

    print("\nVocabulary size:", vocabulary.size)

    print("\nDocument vectors:")

    for i, vector in enumerate(vectors):
        print(
            f"Document {i}:",
            f"{vector.nnz} non-zero coordinates",
        )

    # =====================================================
    # Document Frequency
    # =====================================================

    document_frequencies = Counter(
        token_id for vector in vectors for token_id in vector.indices
    )

    # =====================================================
    # Локальный поиск
    # =====================================================

    def search(query: str):

        query_vector = encoder.encode_query(query)

        query_vector = encoder.apply_idf(
            query_vector,
            document_count=len(documents),
            document_frequencies=document_frequencies,
        )

        scores = [vector.dot(query_vector) for vector in vectors]

        ranking = sorted(
            range(len(documents)),
            key=lambda i: scores[i],
            reverse=True,
        )

        print("\n" + "=" * 60)
        print("Query:", query)

        for rank, i in enumerate(ranking[:3], start=1):
            print(
                f"{rank}.",
                f"{scores[i]:.4f}",
                "|",
                documents[i],
            )

        return ranking, scores

    queries = [
        ("Python", 1),
        ("VectorStore", 3),
        ("get_embedding_dimension", 4),
        ("нейронными сетями", 2),
        ("CUDA_ERROR_OUT_OF_MEMORY", 7),
        ("дифференциальное уравнение", 8),
    ]

    for query, expected in queries:
        ranking, scores = search(query)

        assert ranking[0] == expected, f"Некорректное ранжирование: {query}"

        assert scores[expected] > 0

    print("\nLexical retrieval: OK")

    # =====================================================
    # Проверка прямой формулы BM25
    # =====================================================

    query = "Python"

    query_vector = encoder.encode_query(query)

    query_with_idf = encoder.apply_idf(
        query_vector,
        len(documents),
        document_frequencies,
    )

    result = tokenizer.tokenize(documents[0])

    frequencies = encoder.get_frequencies(result)

    python_id = vocabulary.get_id("python")

    assert python_id is not None

    direct_score = encoder.idf(
        len(documents),
        document_frequencies[python_id],
    ) * encoder.term_weight(
        frequencies["python"],
        result.length,
    )

    vector_score = vectors[0].dot(query_with_idf)

    assert math.isclose(
        direct_score,
        vector_score,
        rel_tol=1e-9,
    )

    print("Direct BM25 formula equivalence: OK")

    # =====================================================
    # Неизвестные термины
    # =====================================================

    size_before = vocabulary.size

    unknown = encoder.encode_query("zzzxxyyqqq")

    assert unknown.is_empty
    assert vocabulary.size == size_before

    assert encoder.encode_document("").is_empty

    # Повторения в запросе не увеличивают вес.

    assert encoder.encode_query("Python") == encoder.encode_query("Python Python")

    print("Query validation: OK")

    # =====================================================
    # Производительность
    # =====================================================

    large_corpus = documents * 1000

    start = perf_counter()

    large_vectors = encoder.encode_documents(large_corpus)

    elapsed = perf_counter() - start

    print("\n" + "=" * 60)
    print("PERFORMANCE")
    print("=" * 60)

    print("Documents:", len(large_vectors))
    print("Time:", round(elapsed, 4), "sec")

    print(
        "Documents/sec:",
        round(len(large_vectors) / elapsed),
    )

    print(
        "Average non-zero coordinates:",
        round(
            sum(v.nnz for v in large_vectors) / len(large_vectors),
            2,
        ),
    )

print("\nВсе технические проверки пройдены!")
