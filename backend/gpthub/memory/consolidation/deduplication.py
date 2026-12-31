from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from gpthub.memory.config import MemoryConfig
from gpthub.memory.enums import (
    Cardinality,
)
from gpthub.memory.extraction.normalizer import (
    NormalizedMemory,
)
from gpthub.memory.models import (
    MemoryRecord,
    utc_now,
)
from gpthub.memory.storage.protocols import (
    MemoryRepository,
    MemoryVectorStore,
)


class EmbeddingProvider(Protocol):
    def embed(
        self,
        text: str,
    ) -> Sequence[float]: ...


class MatchType(StrEnum):
    EXACT = "exact"
    STRUCTURED = "structured"
    SEMANTIC = "semantic"


@dataclass(frozen=True, slots=True)
class MemoryMatch:
    record: MemoryRecord

    match_type: MatchType

    similarity: float = 1.0


@dataclass(slots=True)
class DeduplicationResult:
    exact: list[MemoryMatch] = field(default_factory=list)

    structured: list[MemoryMatch] = field(default_factory=list)

    semantic: list[MemoryMatch] = field(default_factory=list)

    degraded: bool = False

    warnings: list[str] = field(default_factory=list)

    @property
    def has_exact_match(self) -> bool:
        return bool(self.exact)

    @property
    def has_structured_match(self) -> bool:
        return bool(self.structured)

    @property
    def has_semantic_match(self) -> bool:
        return bool(self.semantic)


class DeduplicationEngine:
    def __init__(
        self,
        repository: MemoryRepository,
        vector_store: MemoryVectorStore | None = None,
        embeddings: EmbeddingProvider | None = None,
        config: MemoryConfig | None = None,
    ):
        self.repository = repository
        self.vector_store = vector_store
        self.embeddings = embeddings

        self.config = config if config is not None else MemoryConfig()

    @staticmethod
    def _eligible(
        record: MemoryRecord,
        memory: NormalizedMemory,
        at,
    ) -> bool:

        return (
            record.is_active(at)
            and record.scope == memory.candidate.scope
            and record.memory_type == memory.candidate.memory_type
        )

    def find_exact(
        self,
        memory: NormalizedMemory,
    ) -> list[MemoryMatch]:

        records = self.repository.find_by_hash(
            memory.candidate.scope,
            memory.content_hash,
        )

        at = utc_now()

        return [
            MemoryMatch(
                record=record,
                match_type=MatchType.EXACT,
            )
            for record in records
            if self._eligible(record, memory, at)
        ]

    def find_structured(
        self,
        memory: NormalizedMemory,
    ) -> list[MemoryMatch]:

        if memory.key is None:
            return []

        records = self.repository.find_by_key(
            memory.candidate.scope,
            memory.key,
        )

        at = utc_now()

        matches = []

        for record in records:
            if not self._eligible(
                record,
                memory,
                at,
            ):
                continue

            if (
                memory.key.cardinality == Cardinality.MULTIPLE
                and record.normalized_value != memory.normalized_value
            ):
                continue

            matches.append(
                MemoryMatch(
                    record=record,
                    match_type=MatchType.STRUCTURED,
                )
            )

        return matches

    def find_semantic(
        self,
        memory: NormalizedMemory,
    ) -> list[MemoryMatch]:

        if self.vector_store is None or self.embeddings is None:
            return []

        vector = self.embeddings.embed(memory.candidate.content)

        scope = memory.candidate.scope

        hits = self.vector_store.search(
            vector,
            scopes=[scope],
            top_k=self.config.dense_top_k,
            min_score=(self.config.semantic_related_threshold),
        )

        at = utc_now()

        matches = []

        batch = self.repository.get_many([i for i, _ in hits], scopes=[scope])
        for record_id, score in hits:
            record = batch.get(record_id)

            if record is None:
                continue

            if not self._eligible(
                record,
                memory,
                at,
            ):
                continue

            matches.append(
                MemoryMatch(
                    record=record,
                    match_type=MatchType.SEMANTIC,
                    similarity=score,
                )
            )

        return matches

    def find(
        self,
        memory: NormalizedMemory,
    ) -> DeduplicationResult:

        result = DeduplicationResult()

        result.exact = self.find_exact(memory)

        if result.exact:
            return result

        result.structured = self.find_structured(memory)

        if result.structured:
            return result

        try:
            result.semantic = self.find_semantic(memory)

        except Exception as error:
            result.degraded = True

            result.warnings.append(f"semantic_search_failed:{type(error).__name__}")

        return result
