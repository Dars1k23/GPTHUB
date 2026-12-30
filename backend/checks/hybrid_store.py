import math

from collections import Counter
from dataclasses import replace
from uuid import uuid4

import numpy as np

from gpthub.rag.models import Chunk
from gpthub.rag.retrieval.tokenizer import LexicalTokenizer
from gpthub.rag.storage.vocabulary import Vocabulary
from gpthub.rag.retrieval.bm25 import BM25Encoder, BM25Config
from gpthub.embeddings.model import EmbeddingModel
from gpthub.rag.storage.qdrant import VectorStore


TEXTS = [
    "Python используется для программирования.",
    "Нейронные сети используются для машинного обучения.",
    "VectorStore хранит векторные представления.",
    "Qdrant поддерживает dense и sparse vectors.",
    "Функция get_embedding_dimension возвращает размерность эмбеддингов.",
    "CUDA_ERROR_OUT_OF_MEMORY возникает при нехватке видеопамяти.",
    "Дифференциальные уравнения описывают динамические системы.",
    "Кошки являются домашними животными.",
    "Для поиска документов используется алгоритм BM25.",
    "Градиентный спуск минимизирует функцию потерь.",
]


QUERIES = [
    "Какой язык используется для написания программ?",
    "get_embedding_dimension",
    "CUDA_ERROR_OUT_OF_MEMORY",
    "дифференциальное уравнение",
    "Как найти документы по ключевым словам?",
    "Как оптимизировать функцию потерь?",
]


def print_results(name, results):

    print(f"\n{name}")

    if not results:
        print("Нет результатов")
        return

    for rank, point in enumerate(results, start=1):
        payload = point.payload or {}

        print(f"{rank}. {point.score:.4f} | {payload.get('text', '')}")


def main():

    tokenizer = LexicalTokenizer()

    document_id = str(uuid4())

    chunks = [
        Chunk(
            id=str(uuid4()),
            document_id=document_id,
            text=text,
            index=i,
            metadata={"source": "test"},
        )
        for i, text in enumerate(TEXTS)
    ]

    with Vocabulary() as vocabulary:
        bm25 = BM25Encoder(
            tokenizer=tokenizer,
            vocabulary=vocabulary,
        )

        avgdl = bm25.estimate_avgdl(TEXTS)

        bm25.config = replace(
            bm25.config,
            avgdl=avgdl,
        )

        print(f"Average document length: {avgdl:.4f}")

        sparse_vectors = bm25.encode_chunks(chunks)

        print(f"Vocabulary size: {vocabulary.size}")

        embedding_model = EmbeddingModel()

        dense_vectors = embedding_model.embed_chunks(chunks)

        print(f"Dense shape: {dense_vectors.shape}")

        with VectorStore(dimension=embedding_model.dimension) as store:
            store.add_chunks(
                chunks=chunks,
                dense_vectors=dense_vectors,
                sparse_vectors=sparse_vectors,
            )

            assert store.count() == len(chunks)

            print("\nIndexing: OK")

            store.add_chunks(
                chunks=chunks,
                dense_vectors=dense_vectors,
                sparse_vectors=sparse_vectors,
            )

            assert store.count() == len(chunks)

            print("Repeated upsert: OK")

            # Проверяем IDF Qdrant

            document_frequencies = Counter(
                token_id for vector in sparse_vectors for token_id in vector.indices
            )

            query = bm25.encode_query("get_embedding_dimension")

            weighted_query = bm25.apply_idf(
                query_vector=query,
                document_count=len(chunks),
                document_frequencies=document_frequencies,
            )

            expected_scores = {
                chunk.id: vector.dot(weighted_query)
                for chunk, vector in zip(
                    chunks,
                    sparse_vectors,
                )
            }

            sparse_results = store.search_sparse(
                query_vector=query,
                top_k=len(chunks),
            )

            assert sparse_results

            for point in sparse_results:
                expected = expected_scores[str(point.id)]

                assert math.isclose(
                    point.score,
                    expected,
                    rel_tol=1e-5,
                    abs_tol=1e-6,
                ), f"IDF mismatch: {point.score} != {expected}"

            assert str(sparse_results[0].id) == chunks[4].id

            print("Qdrant IDF equivalence: OK")

            # Сравниваем три вида поиска

            for query_text in QUERIES:
                print("\n" + "=" * 70)
                print(f"Query: {query_text}")

                dense_query = embedding_model.embed_query(query_text)

                sparse_query = bm25.encode_query(query_text)

                dense_results = store.search_dense(
                    query_vector=dense_query,
                    top_k=3,
                )

                sparse_results = store.search_sparse(
                    query_vector=sparse_query,
                    top_k=3,
                )

                hybrid_results = store.search_hybrid(
                    dense_query=dense_query,
                    sparse_query=sparse_query,
                    top_k=3,
                    candidate_k=10,
                )

                assert dense_results
                assert hybrid_results

                for results in (
                    dense_results,
                    sparse_results,
                    hybrid_results,
                ):
                    scores = [point.score for point in results]

                    assert all(
                        a >= b
                        for a, b in zip(
                            scores,
                            scores[1:],
                        )
                    )

                print_results(
                    "DENSE",
                    dense_results,
                )

                print_results(
                    "SPARSE",
                    sparse_results,
                )

                print_results(
                    "HYBRID",
                    hybrid_results,
                )

            # Проверка пустого sparse-запроса

            empty_query = bm25.encode_query("")

            assert empty_query.is_empty

            assert store.search_sparse(empty_query) == []

            dense_query = embedding_model.embed_query("Python")

            fallback_results = store.search_hybrid(
                dense_query=dense_query,
                sparse_query=empty_query,
                top_k=3,
            )

            dense_results = store.search_dense(
                query_vector=dense_query,
                top_k=3,
            )

            assert [point.id for point in fallback_results] == [
                point.id for point in dense_results
            ]

            print("\nEmpty sparse fallback: OK")

            # Фильтрация

            filtered = store.search_hybrid(
                dense_query=dense_query,
                sparse_query=bm25.encode_query("Python"),
                document_id=document_id,
                top_k=3,
            )

            assert filtered

            assert all(
                (point.payload or {}).get("document_id") == document_id
                for point in filtered
            )

            missing = store.search_hybrid(
                dense_query=dense_query,
                sparse_query=bm25.encode_query("Python"),
                document_id=str(uuid4()),
            )

            assert not missing

            print("Document filtering: OK")

            # Получение чанка

            record = store.get_chunk(chunks[0].id)

            assert record is not None

            assert (record.payload or {}).get("text") == chunks[0].text

            print("Chunk retrieval: OK")

            # Удаление

            store.delete_document(document_id)

            assert store.count() == 0

            print("Document deletion: OK")

    print("\nВсе технические проверки пройдены!")


if __name__ == "__main__":
    main()
