import argparse
import time

from uuid import uuid4

import numpy as np
from qdrant_client import models

from gpthub.rag.retrieval.reranker import (
    BaseReranker,
    CrossEncoderReranker,
    QwenReranker,
    RerankerConfig,
)


CASES = [
    (
        "Как вычислить производную функции?",
        [
            "Дифференциальные уравнения описывают системы.",
            "Функция потерь используется в машинном обучении.",
            "Производная вычисляется как предел отношения "
            "приращения функции к приращению аргумента.",
            "Python поддерживает функции.",
            "Интеграл позволяет вычислить площадь.",
        ],
        2,
    ),
    (
        "Как исправить CUDA_ERROR_OUT_OF_MEMORY?",
        [
            "CUDA используется для параллельных вычислений.",
            "Видеокарты ускоряют машинное обучение.",
            "Для устранения CUDA_ERROR_OUT_OF_MEMORY "
            "уменьшите batch size и потребление видеопамяти.",
            "Python поддерживает обработку исключений.",
            "Qdrant хранит векторные представления.",
        ],
        2,
    ),
    (
        "Как реализовать бинарный поиск?",
        [
            "Поиск документов осуществляется через BM25.",
            "Бинарные числа состоят из нулей и единиц.",
            "Линейный поиск перебирает все элементы.",
            "Бинарный поиск делит отсортированный массив пополам на каждой итерации.",
            "Хеш-таблица обеспечивает быстрый поиск.",
        ],
        3,
    ),
    (
        "How does gradient descent minimize loss?",
        [
            "Gradient is a vector of partial derivatives.",
            "Neural networks contain multiple layers.",
            "Gradient descent updates parameters in the "
            "opposite direction of the loss gradient.",
            "The loss function measures prediction errors.",
            "Backpropagation computes gradients.",
        ],
        2,
    ),
    (
        "Что возвращает get_embedding_dimension?",
        [
            "VectorStore хранит эмбеддинги.",
            "EmbeddingModel использует Transformer.",
            "Метод get_embedding_dimension возвращает "
            "размерность выходного вектора эмбеддинга.",
            "Qdrant поддерживает cosine similarity.",
            "Tokenizer разбивает текст на токены.",
        ],
        2,
    ),
]


def make_candidates(documents):

    return [
        models.ScoredPoint(
            id=str(uuid4()),
            version=0,
            score=1.0 / (i + 1),
            payload={
                "text": text,
                "index": i,
            },
        )
        for i, text in enumerate(documents)
    ]


def benchmark(reranker: BaseReranker):

    correct = 0
    reciprocal_ranks = []
    baseline_ranks = []
    latencies = []

    # Прогрев модели
    reranker.score(
        "Python",
        ["Python is a programming language."],
    )

    for query, documents, relevant_index in CASES:
        candidates = make_candidates(documents)

        start = time.perf_counter()

        results = reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=len(candidates),
        )

        elapsed = time.perf_counter() - start

        latencies.append(elapsed)

        print("\n" + "=" * 70)
        print(f"Query: {query}")
        print(f"Latency: {elapsed:.4f} s\n")

        assert len(results) == len(candidates)

        scores = [result.reranker_score for result in results]

        assert np.all(np.isfinite(scores))

        assert all(0.0 <= score <= 1.0 for score in scores)

        assert all(a >= b for a, b in zip(scores, scores[1:]))

        relevant_rank = None

        for result in results:
            payload = result.point.payload or {}
            index = payload.get("index")

            marker = "[RELEVANT]" if index == relevant_index else ""

            print(
                f"{result.rank}. "
                f"Score: {result.reranker_score:.4f} | "
                f"Old rank: {result.original_rank} | "
                f"Change: {result.rank_change:+d} "
                f"{marker}"
            )

            print(f"   {result.text}")

            if index == relevant_index:
                relevant_rank = result.rank

        assert relevant_rank is not None

        correct += int(relevant_rank == 1)

        reciprocal_ranks.append(1.0 / relevant_rank)

        baseline_ranks.append(1.0 / (relevant_index + 1))

    assert reranker.rerank("Python", []) == []

    assert reranker.score("Python", []).shape == (0,)

    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS")
    print("=" * 70)

    print(f"Model: {reranker.model_name}")
    print(f"Device: {reranker.device}")
    print(f"Top-1: {correct}/{len(CASES)}")
    print(f"Baseline MRR: {np.mean(baseline_ranks):.4f}")
    print(f"Reranker MRR: {np.mean(reciprocal_ranks):.4f}")
    print(f"Latency p50: {np.percentile(latencies, 50):.4f} s")
    print(f"Latency p95: {np.percentile(latencies, 95):.4f} s")

    print("\nВсе технические проверки пройдены!")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        choices=["cross", "qwen"],
        default="cross",
    )

    parser.add_argument(
        "--model",
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--device",
        default=None,
    )

    args = parser.parse_args()

    config = RerankerConfig(
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
    )

    start = time.perf_counter()

    if args.backend == "qwen":
        reranker = QwenReranker(
            model_name=(args.model or "Qwen/Qwen3-Reranker-0.6B"),
            config=config,
        )

    else:
        reranker = CrossEncoderReranker(
            model_name=(args.model or "BAAI/bge-reranker-v2-m3"),
            config=config,
        )

    print(f"Model loading: {time.perf_counter() - start:.4f} s")

    benchmark(reranker)


if __name__ == "__main__":
    main()
