import math

from dataclasses import dataclass
from collections.abc import Iterable, Mapping

from gpthub.rag.retrieval.tokenizer import (
    LexicalTokenizer,
    TokenizationResult,
)

from gpthub.rag.storage.vocabulary import Vocabulary
from gpthub.rag.models import Chunk


BM25_VERSION = "1.0.0"


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75
    avgdl: float = 150.0

    weighted_terms: bool = True
    weighted_query: bool = True

    def __post_init__(self):

        if not math.isfinite(self.k1) or self.k1 <= 0:
            raise ValueError("k1 должен быть больше нуля")

        if not math.isfinite(self.b) or not 0 <= self.b <= 1:
            raise ValueError("b должен принадлежать [0, 1]")

        if not math.isfinite(self.avgdl) or self.avgdl <= 0:
            raise ValueError("avgdl должен быть больше нуля")


@dataclass
class SparseVector:
    indices: list[int]
    values: list[float]

    def __post_init__(self):
        if len(self.indices) != len(self.values):
            raise ValueError("Количество индексов и значений не совпадает")

        if any(not isinstance(i, int) or not 0 <= i <= 2**32 - 1 for i in self.indices):
            raise ValueError("Некорректные индексы")
        if any(
            a >= b
            for a, b in zip(
                self.indices,
                self.indices[1:],
            )
        ):
            raise ValueError("Индексы должны быть уникальными и отсортированными")

        if any(not math.isfinite(v) or v <= 0 for v in self.values):
            raise ValueError("Некорректные веса")

    @property
    def nnz(self) -> int:

        return len(self.indices)

    @property
    def is_empty(self) -> bool:

        return self.nnz == 0

    def to_dict(self) -> dict[int, float]:

        return dict(zip(self.indices, self.values))

    @classmethod
    def from_dict(
        cls,
        weights: Mapping[int, float],
    ) -> "SparseVector":

        items = sorted(
            (index, float(value)) for index, value in weights.items() if value != 0
        )

        return cls(
            indices=[index for index, _ in items],
            values=[value for _, value in items],
        )

    def dot(self, other: "SparseVector") -> float:
        """Скалярное произведение двух sparse-векторов."""
        i = 0
        j = 0

        score = 0.0

        while i < len(self.indices) and j < len(other.indices):
            left = self.indices[i]
            right = other.indices[j]

            if left == right:
                score += self.values[i] * other.values[j]

                i += 1
                j += 1

            elif left < right:
                i += 1

            else:
                j += 1

        return score


class BM25Encoder:
    def __init__(
        self,
        tokenizer: LexicalTokenizer,
        vocabulary: Vocabulary,
        config: BM25Config | None = None,
    ):

        self.tokenizer = tokenizer
        self.vocabulary = vocabulary
        self.config = config or BM25Config()

    def get_frequencies(
        self,
        result: TokenizationResult,
    ) -> dict[str, float]:

        if self.config.weighted_terms:
            return result.weighted_frequencies()

        return {
            term: float(frequency) for term, frequency in result.frequencies().items()
        }

    def length_normalization(
        self,
        document_length: int,
    ) -> float:

        if document_length < 0:
            raise ValueError("Длина документа не может быть отрицательной")

        config = self.config

        return config.k1 * (1.0 - config.b + config.b * document_length / config.avgdl)

    def term_weight(
        self,
        frequency: float,
        document_length: int,
    ) -> float:

        if not math.isfinite(frequency) or frequency < 0:
            raise ValueError("Некорректная частота")

        if frequency == 0:
            return 0.0

        normalization = self.length_normalization(document_length)

        return frequency * (self.config.k1 + 1.0) / (frequency + normalization)

    def encode_tokenized_document(
        self,
        result: TokenizationResult,
        add_new: bool = True,
    ) -> SparseVector:

        if result.length == 0:
            return SparseVector([], [])

        frequencies = self.get_frequencies(result)

        encoded = self.vocabulary.encode_frequencies(
            frequencies,
            add_new=add_new,
        )

        normalization = self.length_normalization(result.length)

        k1 = self.config.k1

        weights = {
            token_id: (frequency * (k1 + 1.0) / (frequency + normalization))
            for token_id, frequency in encoded.items()
            if frequency > 0
        }

        return SparseVector.from_dict(weights)

    def encode_document(
        self,
        text: str,
        add_new: bool = True,
    ) -> SparseVector:

        result = self.tokenizer.tokenize(text)

        return self.encode_tokenized_document(
            result,
            add_new=add_new,
        )

    def encode_documents(
        self,
        texts: Iterable[str],
        add_new: bool = True,
    ) -> list[SparseVector]:

        results = [self.tokenizer.tokenize(text) for text in texts]

        # Добавляем все новые термины одной транзакцией.

        if add_new:
            self.vocabulary.add_many(
                term for result in results for term in self.get_frequencies(result)
            )

        return [
            self.encode_tokenized_document(
                result,
                add_new=False,
            )
            for result in results
        ]

    def encode_chunks(
        self,
        chunks: Iterable[Chunk],
        add_new: bool = True,
    ) -> list[SparseVector]:

        return self.encode_documents(
            (chunk.text for chunk in chunks),
            add_new=add_new,
        )

    def encode_query(
        self,
        query: str,
    ) -> SparseVector:

        result = self.tokenizer.tokenize(query)

        weights: dict[str, float] = {}

        for token in result.tokens:
            for feature in token.features:
                weight = feature.weight if self.config.weighted_query else 1.0

                # Повторение термина в запросе
                # не должно бесконтрольно увеличивать вес.

                weights[feature.term] = max(
                    weights.get(feature.term, 0.0),
                    weight,
                )

        encoded = self.vocabulary.encode_frequencies(
            weights,
            add_new=False,
        )

        return SparseVector.from_dict(encoded)

    def estimate_avgdl(
        self,
        texts: Iterable[str],
    ) -> float:

        total_length = 0
        count = 0

        for text in texts:
            result = self.tokenizer.tokenize(text)

            if result.length == 0:
                continue

            total_length += result.length
            count += 1

        if count == 0:
            raise ValueError("Корпус не содержит токенов")

        return total_length / count

    # -----------------------------------------------------
    # IDF для локальной проверки
    # -----------------------------------------------------

    @staticmethod
    def idf(
        document_count: int,
        document_frequency: int,
    ) -> float:

        if document_count <= 0 or not 0 <= document_frequency <= document_count:
            raise ValueError("Некорректная статистика корпуса")

        return math.log1p(
            (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
        )

    # -----------------------------------------------------
    # Локальная проверка BM25
    # -----------------------------------------------------

    def apply_idf(
        self,
        query_vector: SparseVector,
        document_count: int,
        document_frequencies: Mapping[int, int],
    ) -> SparseVector:

        weights = {}

        for token_id, weight in zip(
            query_vector.indices,
            query_vector.values,
        ):
            df = document_frequencies.get(token_id, 0)

            weights[token_id] = weight * self.idf(document_count, df)

        return SparseVector.from_dict(weights)
