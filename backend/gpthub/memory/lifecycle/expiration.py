from datetime import datetime

from gpthub.memory.enums import MemoryStatus

from gpthub.memory.models import (
    MemoryRecord,
    utc_now,
)


class ExpirationEngine:
    ELIGIBLE_STATUSES = {
        MemoryStatus.ACTIVE,
        MemoryStatus.PENDING,
        MemoryStatus.ARCHIVED,
    }

    @staticmethod
    def deadline(
        record: MemoryRecord,
    ) -> datetime | None:

        deadlines = [
            value
            for value in (
                record.valid_to,
                record.expires_at,
            )
            if value is not None
        ]

        return min(deadlines) if deadlines else None

    def should_expire(
        self,
        record: MemoryRecord,
        now: datetime | None = None,
    ) -> bool:

        now = now or utc_now()

        if now.utcoffset() is None:
            raise ValueError("Expected timezone-aware datetime")

        if record.status not in self.ELIGIBLE_STATUSES:
            return False

        deadline = self.deadline(record)

        return deadline is not None and now >= deadline
