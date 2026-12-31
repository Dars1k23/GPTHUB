from .deduplication import (
    DeduplicationEngine,
    DeduplicationResult,
    EmbeddingProvider,
    MemoryMatch,
    MatchType,
)

from .conflicts import (
    ConflictResolver,
    SemanticRelation,
    SemanticComparator,
)

from .comparator import LLMSemanticComparator

from .versioning import VersionManager

from .consolidator import MemoryConsolidator


__all__ = [
    "DeduplicationEngine",
    "DeduplicationResult",
    "EmbeddingProvider",
    "MemoryMatch",
    "MatchType",
    "ConflictResolver",
    "SemanticRelation",
    "SemanticComparator",
    "LLMSemanticComparator",
    "VersionManager",
    "MemoryConsolidator",
]
