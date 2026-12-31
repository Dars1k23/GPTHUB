from datetime import timedelta
from uuid import uuid4

from gpthub.memory.enums import MemoryStatus
from gpthub.memory.extraction.normalizer import (
    NormalizedMemory,
)
from gpthub.memory.models import (
    MemoryRecord,
    utc_now,
)


class VersionManager:
    def supersede(
        self,
        existing: MemoryRecord,
        incoming: NormalizedMemory,
    ) -> tuple[MemoryRecord, MemoryRecord]:

        candidate = incoming.candidate

        if existing.scope != candidate.scope:
            raise ValueError("Scope mismatch")

        if existing.key != incoming.key:
            raise ValueError("Memory key mismatch")

        if existing.memory_type != candidate.memory_type:
            raise ValueError("Memory type mismatch")

        if not existing.is_active():
            raise ValueError("Record is not active")

        now = max(
            utc_now(),
            existing.valid_from + timedelta(microseconds=1),
            existing.updated_at,
        )

        if candidate.valid_from is not None:
            if (
                candidate.valid_from <= existing.valid_from
                or candidate.valid_from > now
            ):
                raise ValueError(
                    "Backfill or future replacement requires explicit review"
                )
            boundary = candidate.valid_from
        else:
            boundary = now

        old_data = existing.model_dump()

        old_data.update(
            status=MemoryStatus.SUPERSEDED,
            valid_to=boundary,
            updated_at=now,
        )

        previous = MemoryRecord.model_validate(old_data)

        new_data = existing.model_dump()

        new_data.update(
            id=uuid4(),
            logical_id=existing.logical_id,
            version=existing.version + 1,
            supersedes_id=existing.id,
            content=candidate.content,
            value=candidate.value,
            normalized_value=(incoming.normalized_value),
            content_hash=incoming.content_hash,
            importance=candidate.importance,
            confidence=min(
                candidate.confidence,
                candidate.source.confidence,
            ),
            stability=candidate.stability,
            verification_status=(candidate.verification_status),
            status=MemoryStatus.ACTIVE,
            created_at=now,
            updated_at=now,
            valid_from=boundary,
            valid_to=candidate.valid_to,
            expires_at=candidate.expires_at,
            last_confirmed_at=now,
            last_accessed_at=None,
            access_count=0,
            source_ids=[candidate.source.id],
            metadata={
                **candidate.metadata,
                "identity_hash": (incoming.identity_hash),
            },
        )

        current = MemoryRecord.model_validate(new_data)

        return previous, current
