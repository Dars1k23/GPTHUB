from dataclasses import dataclass, field

from gpthub.memory.enums import SearchMethod

from gpthub.memory.models import (
    MemoryRecord,
    MemoryQuery,
    MemoryDiagnostics,
)


@dataclass(frozen=True, slots=True)
class SearchHit:
    record: MemoryRecord
    method: SearchMethod
    score: float


@dataclass(slots=True)
class FusedCandidate:
    record: MemoryRecord

    fusion_score: float = 0.0

    scores: dict[SearchMethod, float] = field(default_factory=dict)

    ranks: dict[SearchMethod, int] = field(default_factory=dict)

    @property
    def methods(self) -> list[SearchMethod]:
        return list(self.scores)


@dataclass(slots=True)
class RetrievalResult:
    query: MemoryQuery

    candidates: list[FusedCandidate] = field(default_factory=list)

    diagnostics: MemoryDiagnostics = field(default_factory=MemoryDiagnostics)
