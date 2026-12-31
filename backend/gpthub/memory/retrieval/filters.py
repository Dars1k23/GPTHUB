from datetime import datetime

from gpthub.memory.enums import (
    MemoryStatus,
    VerificationStatus,
)
from gpthub.memory.models import (
    MemoryAccessContext,
    MemoryQuery,
    MemoryRecord,
    ScopeRef,
    utc_now,
)


class RetrievalFilter:
    @staticmethod
    def allowed_scopes(
        query: MemoryQuery,
        access: MemoryAccessContext,
    ) -> list[ScopeRef]:

        if not access.is_saved_chat:
            return []

        requested = query.scopes or access.allowed_scopes

        result = []

        for scope in requested:
            if access.can_read(scope) and scope not in result:
                result.append(scope)

        return result

    @staticmethod
    def accepts(
        record: MemoryRecord,
        query: MemoryQuery,
        scopes: list[ScopeRef],
        now: datetime | None = None,
    ) -> bool:

        now = now or utc_now()

        if record.scope not in scopes:
            return False

        if record.verification_status in (
            VerificationStatus.REJECTED,
            VerificationStatus.DISPUTED,
        ):
            return False

        if record.status in (
            MemoryStatus.PENDING,
            MemoryStatus.INVALIDATED,
        ):
            return False

        if query.memory_types and record.memory_type not in query.memory_types:
            return False

        if query.categories and record.category not in query.categories:
            return False

        if query.subject is not None:
            if record.key is None or record.key.subject != query.subject:
                return False

        if query.predicate is not None:
            if record.key is None or record.key.predicate != query.predicate:
                return False

        if query.as_of is not None:
            at = query.as_of

            if record.valid_from > at:
                return False

            if record.valid_to is not None and at >= record.valid_to:
                return False

            if record.expires_at is not None and at >= record.expires_at:
                return False

        elif (
            query.include_historical
            and record.valid_from > now
            and query.time_to is None
        ):
            return False
        elif not query.include_historical:
            if not record.is_active(now):
                return False

        return record.overlaps(query.time_from, query.time_to)
