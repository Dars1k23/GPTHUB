import math

from gpthub.memory.config import MemoryConfig
from gpthub.memory.enums import SearchMethod
from gpthub.memory.models import MemoryQuery

from gpthub.memory.retrieval.models import (
    FusedCandidate,
)


def clamp(value: float) -> float:

    if not math.isfinite(value):
        return 0.0

    return max(0.0, min(1.0, value))


class RelevanceEstimator:
    def __init__(
        self,
        config: MemoryConfig | None = None,
    ):
        self.config = config or MemoryConfig()

    def normalize_dense(
        self,
        score: float,
    ) -> float:

        floor = self.config.dense_relevance_floor

        return clamp((score - floor) / (1.0 - floor))

    def normalize_lexical(
        self,
        score: float,
    ) -> float:

        if not math.isfinite(score) or score <= 0:
            return 0.0

        alpha = self.config.lexical_saturation

        return clamp(score / (score + alpha))

    def normalize_structured(
        self,
        score: float,
    ) -> float:

        return clamp(score)

    def estimate(
        self,
        candidate: FusedCandidate,
        query: MemoryQuery,
    ) -> float:

        scores = candidate.scores

        evidence = []

        if SearchMethod.STRUCTURED in scores:
            evidence.append(self.normalize_structured(scores[SearchMethod.STRUCTURED]))

        if SearchMethod.LEXICAL in scores:
            evidence.append(self.normalize_lexical(scores[SearchMethod.LEXICAL]))

        if SearchMethod.DENSE in scores:
            evidence.append(self.normalize_dense(scores[SearchMethod.DENSE]))

        if not evidence:
            # Temporal-only queries are valid when
            # no textual search was requested.

            if not query.text.strip() and SearchMethod.TEMPORAL in scores:
                return clamp(scores[SearchMethod.TEMPORAL])

            return 0.0

        evidence.sort(reverse=True)

        strongest = evidence[0]

        second = evidence[1] if len(evidence) > 1 else 0.0

        beta = self.config.relevance_agreement_bonus

        relevance = strongest + beta * (1.0 - strongest) * second

        return clamp(relevance)
