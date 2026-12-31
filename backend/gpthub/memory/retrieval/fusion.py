import math

from gpthub.memory.enums import SearchMethod

from .models import (
    SearchHit,
    FusedCandidate,
)


DEFAULT_WEIGHTS = {
    SearchMethod.STRUCTURED: 1.5,
    SearchMethod.LEXICAL: 1.0,
    SearchMethod.DENSE: 1.0,
    SearchMethod.TEMPORAL: 0.5,
}


class ReciprocalRankFusion:
    def __init__(
        self,
        k: int = 60,
        weights: dict[SearchMethod, float] | None = None,
    ):

        if k <= 0:
            raise ValueError("k must be positive")

        self.k = k

        self.weights = {
            **DEFAULT_WEIGHTS,
            **(weights or {}),
        }

        for weight in self.weights.values():
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Invalid weight")

    def fuse(
        self,
        results: dict[
            SearchMethod,
            list[SearchHit],
        ],
        top_k: int | None = None,
    ) -> list[FusedCandidate]:

        if top_k is not None and top_k < 0:
            raise ValueError("Invalid top_k")

        candidates = {}

        for method, hits in results.items():
            weight = self.weights.get(
                method,
                1.0,
            )

            if weight == 0:
                continue

            seen = set()
            rank = 0

            for hit in hits:
                if hit.method != method:
                    raise ValueError("Search method mismatch")

                if not math.isfinite(hit.score):
                    continue

                record_id = hit.record.id

                if record_id in seen:
                    continue

                seen.add(record_id)

                rank += 1

                candidate = candidates.get(record_id)

                if candidate is None:
                    candidate = FusedCandidate(record=hit.record)

                    candidates[record_id] = candidate

                candidate.fusion_score += weight / (self.k + rank)

                candidate.scores[method] = hit.score

                candidate.ranks[method] = rank

        ranked = sorted(
            candidates.values(),
            key=lambda candidate: (
                -candidate.fusion_score,
                str(candidate.record.id),
            ),
        )

        if top_k is not None:
            return ranked[:top_k]

        return ranked
