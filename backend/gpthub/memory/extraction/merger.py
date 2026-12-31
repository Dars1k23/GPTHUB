from dataclasses import dataclass, field

from gpthub.memory.enums import ExtractionMethod

from gpthub.memory.models import MemoryCandidate

from .normalizer import (
    MemoryNormalizer,
    NormalizedMemory,
)


@dataclass(slots=True)
class MergeResult:
    candidates: list[NormalizedMemory] = field(default_factory=list)

    duplicates: int = 0

    rejected: int = 0


class CandidateMerger:
    def __init__(
        self,
        normalizer: MemoryNormalizer | None = None,
    ):
        self.normalizer = normalizer if normalizer is not None else MemoryNormalizer()

    @staticmethod
    def _priority(
        memory: NormalizedMemory,
    ) -> tuple:

        candidate = memory.candidate

        deterministic = (
            candidate.source.extraction_method == ExtractionMethod.RULE_BASED
        )

        return (
            deterministic,
            min(
                candidate.confidence,
                candidate.source.confidence,
            ),
            candidate.importance,
        )

    def merge(
        self,
        candidates: list[MemoryCandidate],
    ) -> MergeResult:

        result = MergeResult()

        unique: dict[str, NormalizedMemory] = {}

        for candidate in candidates:
            try:
                normalized = self.normalizer.normalize(candidate)

            except (ValueError, TypeError):
                result.rejected += 1
                continue

            key = normalized.content_hash

            existing = unique.get(key)

            if existing is None:
                unique[key] = normalized
                continue

            result.duplicates += 1

            if self._priority(normalized) > self._priority(existing):
                unique[key] = normalized

        result.candidates = list(unique.values())

        return result
