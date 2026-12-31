from dataclasses import dataclass, field
from .enums import MemoryOperation
from gpthub.memory.enums import MemoryIntent

from gpthub.memory.models import (
    MemoryBatchWriteResult,
    MemoryRecord,
)

from gpthub.memory.router import MemoryRoute
from gpthub.memory.policy import PolicyDecision


@dataclass(slots=True)
class ObservationResult:
    route: MemoryRoute
    policy: PolicyDecision

    writes: MemoryBatchWriteResult = field(default_factory=MemoryBatchWriteResult)

    extracted_candidates: int = 0

    requires_action: bool = False
    degraded: bool = False

    elapsed_ms: float = 0.0

    warnings: list[str] = field(default_factory=list)

    @property
    def intent(self) -> MemoryIntent:
        return self.route.intent

    @property
    def saved_count(self) -> int:

        operations = {
            MemoryOperation.CREATE,
            MemoryOperation.REINFORCE,
            MemoryOperation.UPDATE,
            MemoryOperation.MERGE,
            MemoryOperation.SUPERSEDE,
        }

        return sum(
            write.success and write.operation in operations
            for write in self.writes.results
        )

    @property
    def pending_count(self) -> int:

        return sum(
            write.success and write.operation == MemoryOperation.PENDING
            for write in self.writes.results
        )

    @property
    def failed_count(self) -> int:

        return self.writes.failed

    @property
    def ignored_count(self) -> int:

        return sum(
            write.success and write.operation == MemoryOperation.IGNORE
            for write in self.writes.results
        )


@dataclass(slots=True)
class InspectionResult:
    records: list[MemoryRecord] = field(default_factory=list)

    total: int = 0
    offset: int = 0
    limit: int = 50

    authorized: bool = False

    @property
    def has_more(self) -> bool:

        return self.offset + len(self.records) < self.total
