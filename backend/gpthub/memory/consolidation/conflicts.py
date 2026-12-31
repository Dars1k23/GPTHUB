from enum import StrEnum
from typing import Protocol

from gpthub.memory.config import MemoryConfig
from gpthub.memory.enums import (
    Cardinality,
    MemoryOperation,
    MemorySourceType,
    VerificationStatus,
)
from gpthub.memory.extraction.normalizer import (
    NormalizedMemory,
)
from gpthub.memory.models import (
    ConsolidationDecision,
    MemoryRecord,
)

from .deduplication import (
    DeduplicationResult,
)


class SemanticRelation(StrEnum):
    EQUIVALENT = "equivalent"
    CONTRADICTORY = "contradictory"
    RELATED = "related"
    UNRELATED = "unrelated"
    UNCERTAIN = "uncertain"


class SemanticComparator(Protocol):
    def compare(
        self,
        existing: MemoryRecord,
        incoming: NormalizedMemory,
    ) -> SemanticRelation: ...


class ConflictResolver:
    def __init__(
        self,
        comparator: SemanticComparator | None = None,
        config: MemoryConfig | None = None,
    ):
        self.comparator = comparator
        self.config = config or MemoryConfig()

    @staticmethod
    def _confidence(
        memory: NormalizedMemory,
    ) -> float:

        candidate = memory.candidate

        return min(
            candidate.confidence,
            candidate.source.confidence,
        )

    @staticmethod
    def _explicit(
        memory: NormalizedMemory,
    ) -> bool:

        return memory.candidate.source.source_type == MemorySourceType.EXPLICIT

    def _decision(
        self,
        memory: NormalizedMemory,
        operation: MemoryOperation,
        reason: str,
        target: MemoryRecord | None = None,
    ) -> ConsolidationDecision:

        return ConsolidationDecision(
            candidate_id=memory.candidate.id,
            operation=operation,
            target_id=(target.id if target is not None else None),
            confidence=self._confidence(memory),
            reason=reason,
        )

    def _resolve_conflict(
        self,
        memory: NormalizedMemory,
        existing: MemoryRecord,
    ) -> ConsolidationDecision:

        candidate = memory.candidate

        confidence = self._confidence(memory)

        if confidence < (self.config.extraction_min_confidence):
            return self._decision(
                memory,
                MemoryOperation.PENDING,
                "insufficient_confidence",
                existing,
            )

        if existing.pinned:
            return self._decision(
                memory,
                MemoryOperation.PENDING,
                "existing_memory_pinned",
                existing,
            )

        if self._explicit(memory):
            return self._decision(
                memory,
                MemoryOperation.SUPERSEDE,
                "explicit_user_update",
                existing,
            )

        if candidate.source.observed_at <= existing.valid_from:
            return self._decision(
                memory,
                MemoryOperation.PENDING,
                "out_of_order_evidence",
                existing,
            )

        if existing.verification_status == VerificationStatus.CONFIRMED:
            return self._decision(
                memory,
                MemoryOperation.PENDING,
                "conflicts_with_confirmed_memory",
                existing,
            )

        spec = memory.property_spec

        if spec is None:
            return self._decision(
                memory,
                MemoryOperation.PENDING,
                "unknown_property",
                existing,
            )

        if spec.stability >= 0.8:
            return self._decision(
                memory,
                MemoryOperation.PENDING,
                "stable_property_conflict",
                existing,
            )

        if confidence < existing.confidence:
            return self._decision(
                memory,
                MemoryOperation.PENDING,
                "weaker_incoming_evidence",
                existing,
            )

        return self._decision(
            memory,
            MemoryOperation.SUPERSEDE,
            "newer_mutable_property",
            existing,
        )

    def resolve(
        self,
        memory: NormalizedMemory,
        matches: DeduplicationResult,
        requires_review: bool = False,
    ) -> ConsolidationDecision:

        if requires_review and len(matches.exact) == 1:
            return self._decision(memory, MemoryOperation.IGNORE, "already_active")
        if requires_review:
            previous = matches.exact or matches.structured
            return self._decision(
                memory,
                MemoryOperation.PENDING,
                "review_required",
                previous[0].record if len(previous) == 1 else None,
            )

        if matches.exact:
            if len(matches.exact) > 1:
                return self._decision(
                    memory,
                    MemoryOperation.PENDING,
                    "multiple_exact_records",
                )

            return self._decision(
                memory,
                MemoryOperation.REINFORCE,
                "exact_duplicate",
                matches.exact[0].record,
            )

        if matches.structured:
            if len(matches.structured) > 1:
                return self._decision(
                    memory,
                    MemoryOperation.PENDING,
                    "ambiguous_structured_conflict",
                )

            existing = matches.structured[0].record

            if existing.normalized_value == memory.normalized_value:
                return self._decision(
                    memory,
                    MemoryOperation.REINFORCE,
                    "same_structured_value",
                    existing,
                )

            if memory.key is not None and memory.key.cardinality == Cardinality.SINGLE:
                return self._resolve_conflict(
                    memory,
                    existing,
                )

        related_ids = []

        comparable = [m for m in matches.semantic if m.record.key == memory.key]
        for match in comparable[: self.config.max_semantic_comparisons]:
            if self.comparator is None:
                continue

            try:
                relation = self.comparator.compare(
                    match.record,
                    memory,
                )

            except Exception:
                continue

            if relation == SemanticRelation.EQUIVALENT:
                if match.similarity >= self.config.semantic_duplicate_threshold:
                    return self._decision(
                        memory,
                        MemoryOperation.REINFORCE,
                        "semantic_equivalence",
                        match.record,
                    )

            if relation == SemanticRelation.CONTRADICTORY:
                return self._decision(
                    memory,
                    MemoryOperation.PENDING,
                    "semantic_contradiction",
                    match.record,
                )

            if relation == SemanticRelation.RELATED:
                related_ids.append(match.record.id)

        decision = self._decision(
            memory,
            MemoryOperation.CREATE,
            "new_knowledge",
        )

        decision.related_ids = related_ids

        return decision
