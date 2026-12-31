from time import perf_counter

from gpthub.memory.config import MemoryConfig
from gpthub.memory.enums import SearchMethod

from gpthub.memory.models import (
    MemoryHit,
    MemoryResult,
    utc_now,
)

from gpthub.memory.retrieval.models import (
    RetrievalResult,
)

from .relevance import RelevanceEstimator
from .importance import ImportanceEstimator
from .freshness import FreshnessEstimator


class MemoryRanker:
    def __init__(
        self,
        config: MemoryConfig | None = None,
        relevance: RelevanceEstimator | None = None,
        importance: ImportanceEstimator | None = None,
        freshness: FreshnessEstimator | None = None,
    ):

        self.config = config or MemoryConfig()

        self.relevance = relevance or RelevanceEstimator(self.config)

        self.importance = importance or ImportanceEstimator(self.config)

        self.freshness = freshness or FreshnessEstimator(self.config)

    def rank(
        self,
        retrieval: RetrievalResult,
    ) -> MemoryResult:

        started = perf_counter()

        query = retrieval.query

        diagnostics = retrieval.diagnostics.model_copy(deep=True)

        result = MemoryResult(
            query=query,
            diagnostics=diagnostics,
        )

        if not self.config.enabled:
            result.diagnostics.returned_candidates = 0

            return result

        now = utc_now()

        minimum_relevance = max(
            query.min_relevance,
            self.config.min_relevance,
        )

        hits = []

        rejected_relevance = 0
        rejected_confidence = 0

        for candidate in retrieval.candidates:
            record = candidate.record

            confidence = record.confidence

            if confidence < self.config.min_memory_confidence:
                rejected_confidence += 1

                continue

            relevance = self.relevance.estimate(
                candidate,
                query,
            )

            if relevance < minimum_relevance:
                rejected_relevance += 1

                continue

            importance = self.importance.estimate(record)

            freshness = self.freshness.estimate(
                record,
                query,
                now,
            )

            hit = MemoryHit(
                record=record,
                relevance=relevance,
                importance=importance,
                freshness=freshness,
                confidence=confidence,
                dense_score=candidate.scores.get(SearchMethod.DENSE),
                lexical_score=candidate.scores.get(SearchMethod.LEXICAL),
                structured_score=candidate.scores.get(SearchMethod.STRUCTURED),
                temporal_score=candidate.scores.get(SearchMethod.TEMPORAL),
                fusion_score=candidate.fusion_score,
                methods=candidate.methods,
            )

            hits.append(hit)

        hits.sort(
            key=lambda hit: (
                -hit.utility,
                -hit.relevance,
                -(hit.fusion_score or 0.0),
                -hit.confidence,
                str(hit.record.id),
            )
        )

        result.hits = hits[: query.top_k]

        diagnostics.filtered_candidates += rejected_relevance + rejected_confidence

        diagnostics.returned_candidates = len(result.hits)

        diagnostics.elapsed_ms += (perf_counter() - started) * 1000

        return result
