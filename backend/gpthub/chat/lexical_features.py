from collections.abc import Mapping
from functools import cached_property
from math import isfinite

from gpthub.rag.retrieval.tokenizer import (
    LexicalTokenizer,
)


class LexicalFeatureExtractor:
    def __init__(
        self,
        tokenizer: LexicalTokenizer | None = None,
    ):
        self._tokenizer = tokenizer

    @cached_property
    def tokenizer(self) -> LexicalTokenizer:
        if self._tokenizer is not None:
            return self._tokenizer

        return LexicalTokenizer()

    def __call__(self, text: str) -> dict[str, float]:
        if not isinstance(text, str):
            raise TypeError("Text must be a string")

        result = self.tokenizer.tokenize(text)

        features: dict[str, float] = {}

        for token in result.tokens:
            for feature in token.features:
                weight = feature.weight

                if not isfinite(weight) or weight <= 0:
                    continue

                features[feature.term] = max(
                    features.get(feature.term, 0.0),
                    weight,
                )

        return features


def merge_features(
    *vectors: Mapping[str, float],
) -> dict[str, float]:

    result: dict[str, float] = {}

    for vector in vectors:
        for term, weight in vector.items():
            result[term] = max(
                result.get(term, 0.0),
                weight,
            )

    return result


def weighted_jaccard(
    first: Mapping[str, float],
    second: Mapping[str, float],
) -> float:

    terms = first.keys() | second.keys()

    if not terms:
        return 0.0

    intersection = sum(
        min(
            first.get(term, 0.0),
            second.get(term, 0.0),
        )
        for term in terms
    )

    union = sum(
        max(
            first.get(term, 0.0),
            second.get(term, 0.0),
        )
        for term in terms
    )

    if union <= 0:
        return 0.0

    return intersection / union


def weighted_novelty(
    query: Mapping[str, float],
    candidate: Mapping[str, float],
    covered: Mapping[str, float],
) -> float:

    total_weight = sum(query.values())

    if total_weight <= 0:
        return 0.0

    gain = 0.0

    for term, query_weight in query.items():
        previous = min(
            query_weight,
            covered.get(term, 0.0),
        )

        updated = min(
            query_weight,
            max(
                covered.get(term, 0.0),
                candidate.get(term, 0.0),
            ),
        )

        gain += updated - previous

    return gain / total_weight
