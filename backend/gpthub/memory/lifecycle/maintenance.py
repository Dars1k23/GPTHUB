from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

from gpthub.memory.config import MemoryConfig
from gpthub.memory.enums import (
    Cardinality,
    MemoryStatus,
    VerificationStatus,
)
from gpthub.memory.models import (
    MemoryAccessContext,
    MemoryQuery,
    MemoryRecord,
    utc_now,
)
from gpthub.memory.ranking import (
    FreshnessEstimator,
)
from gpthub.memory.storage.protocols import (
    MemoryRepository,
)

from .expiration import ExpirationEngine
from .transitions import MemoryTransitions


@dataclass(slots=True)
class MaintenanceResult:
    scanned: int = 0
    expired: int = 0
    archived: int = 0
    unchanged: int = 0
    warnings: list[str] = field(default_factory=list)


class MemoryMaintenance:
    def __init__(
        self,
        repository: MemoryRepository,
        config: MemoryConfig | None = None,
        sync=None,
    ):

        self.repository = repository
        self.sync = sync

        self.config = config or MemoryConfig()

        self.expiration = ExpirationEngine()

        self.freshness = FreshnessEstimator(self.config)

    def _transition(
        self,
        record: MemoryRecord,
        target: MemoryStatus,
        now: datetime,
        **changes,
    ) -> MemoryRecord:

        MemoryTransitions.validate(
            record.status,
            target,
        )

        data = record.model_dump()

        data.update(changes)

        data.update(
            {
                "status": target,
                "updated_at": max(now, record.updated_at),
            }
        )

        updated = MemoryRecord.model_validate(data)

        return self.repository.update(updated)

    def _has_active_conflict(
        self,
        record: MemoryRecord,
        now: datetime,
    ) -> bool:

        versions = self.repository.get_versions(
            record.logical_id,
            scopes=[record.scope],
        )

        if any(
            item.id != record.id and item.version > record.version for item in versions
        ):
            return True

        if record.key is None:
            return False

        matches = self.repository.find_by_key(
            record.scope,
            record.key,
        )

        for other in matches:
            if other.id == record.id:
                continue

            if other.memory_type != record.memory_type:
                continue

            if not other.is_active(now):
                continue

            if record.key.cardinality == Cardinality.SINGLE:
                return True

            if other.normalized_value == record.normalized_value:
                return True

        return False

    def should_archive(
        self,
        record: MemoryRecord,
        now: datetime,
    ) -> bool:

        if not self.config.auto_archive_enabled:
            return False

        if record.status != MemoryStatus.ACTIVE:
            return False

        if record.pinned:
            return False

        if record.importance > self.config.archive_importance_threshold:
            return False

        age = self.freshness.age_days(
            record,
            now,
        )

        if age < self.config.archive_min_age_days:
            return False

        freshness = self.freshness.estimate(
            record,
            MemoryQuery(text="maintenance"),
            now,
        )

        return freshness <= self.config.archive_freshness_threshold

    def maintain(
        self,
        access: MemoryAccessContext,
        now: datetime | None = None,
    ) -> MaintenanceResult:

        now = now or utc_now()

        if now.utcoffset() is None:
            raise ValueError("Expected timezone-aware datetime")

        result = MaintenanceResult()

        if (
            not self.config.enabled
            or not access.memory_enabled
            or not access.is_saved_chat
            or access.is_system_task
        ):
            return result

        scopes = [scope for scope in access.writable_scopes if access.can_write(scope)]

        if not scopes:
            return result

        records = self.repository.list_records(
            scopes=scopes,
            statuses=[
                MemoryStatus.ACTIVE,
                MemoryStatus.PENDING,
                MemoryStatus.ARCHIVED,
            ],
        )

        for snapshot in records:
            if not self.expiration.should_expire(
                snapshot, now
            ) and not self.should_archive(snapshot, now):
                result.scanned += 1
                result.unchanged += 1
                continue
            with self.repository.transaction():
                record = self.repository.get(
                    snapshot.id,
                    scopes=scopes,
                )

                if record is None:
                    continue

                result.scanned += 1

                if self.expiration.should_expire(record, now):
                    self._transition(
                        record,
                        MemoryStatus.EXPIRED,
                        now,
                    )

                    result.expired += 1

                elif self.should_archive(record, now):
                    self._transition(
                        record,
                        MemoryStatus.ARCHIVED,
                        now,
                    )

                    result.archived += 1

                else:
                    result.unchanged += 1
                    continue
            if self.sync:
                result.warnings.extend(self.sync.sync(record.id, record.scope))

        return result

    def confirm(
        self,
        record_id: UUID,
        access: MemoryAccessContext,
    ) -> MemoryRecord | None:

        now = utc_now()

        with self.repository.transaction():
            record = self.repository.get(
                record_id,
                scopes=access.allowed_scopes,
            )

            if record is None:
                return None

            if not access.can_write(record.scope):
                return None

            if record.status != MemoryStatus.PENDING:
                return None

            if not record.is_valid_at(now):
                return None

            if record.metadata.get("conflict_target_id") or self._has_active_conflict(
                record, now
            ):
                return None

            updated = self._transition(
                record,
                MemoryStatus.ACTIVE,
                now,
                verification_status=(VerificationStatus.CONFIRMED),
                last_confirmed_at=now,
                confidence=1.0,
            )

        if self.sync:
            self.sync.sync(updated.id, updated.scope)
        return updated

    def reject(
        self,
        record_id: UUID,
        access: MemoryAccessContext,
    ) -> MemoryRecord | None:

        now = utc_now()

        with self.repository.transaction():
            record = self.repository.get(
                record_id,
                scopes=access.allowed_scopes,
            )

            if record is None:
                return None

            if not access.can_write(record.scope):
                return None

            if record.status != MemoryStatus.PENDING:
                return None

            return self._transition(
                record,
                MemoryStatus.INVALIDATED,
                now,
                verification_status=(VerificationStatus.REJECTED),
            )

    def restore(
        self,
        record_id: UUID,
        access: MemoryAccessContext,
    ) -> MemoryRecord | None:

        now = utc_now()

        with self.repository.transaction():
            record = self.repository.get(
                record_id,
                scopes=access.allowed_scopes,
            )

            if record is None:
                return None

            if not access.can_write(record.scope):
                return None

            if record.status != MemoryStatus.ARCHIVED:
                return None

            if record.verification_status in (
                VerificationStatus.REJECTED,
                VerificationStatus.DISPUTED,
            ):
                return None

            if not record.is_valid_at(now):
                return None

            if self._has_active_conflict(record, now):
                return None

            updated = self._transition(
                record,
                MemoryStatus.ACTIVE,
                now,
            )

        if self.sync:
            self.sync.sync(updated.id, updated.scope)
        return updated

    def accept_replacement(
        self, pending_id: UUID, expected_id: UUID, access: MemoryAccessContext
    ):
        """Approve exactly the pair displayed to the user, never a later version."""
        now = utc_now()
        with self.repository.transaction():
            proposal = self.repository.get(pending_id, scopes=access.allowed_scopes)
            if (
                not proposal
                or not access.can_write(proposal.scope)
                or proposal.status != MemoryStatus.PENDING
                or not proposal.is_valid_at(now)
                or proposal.metadata.get("conflict_target_id") != str(expected_id)
            ):
                return None
            old = self.repository.get(expected_id, scopes=[proposal.scope])
            if (
                not old
                or not old.is_active(now)
                or not old.key
                or old.key != proposal.key
                or old.key.cardinality != Cardinality.SINGLE
                or old.memory_type != proposal.memory_type
                or old.normalized_value == proposal.normalized_value
                or now <= old.valid_from
            ):
                return None
            self._transition(old, MemoryStatus.SUPERSEDED, now, valid_to=now)
            data = proposal.model_dump(exclude={"id"})
            data["metadata"].pop("conflict_target_id", None)
            data.update(
                logical_id=old.logical_id,
                supersedes_id=old.id,
                version=old.version + 1,
                owner_id=old.owner_id,
                pinned=old.pinned,
                category=old.category,
                created_at=now,
                updated_at=now,
                valid_from=now,
                status=MemoryStatus.ACTIVE,
                verification_status=VerificationStatus.CONFIRMED,
                last_confirmed_at=now,
                confidence=1.0,
            )
            updated = self.repository.add(MemoryRecord.model_validate(data))
            if not self.repository.delete(proposal.id, scopes=[proposal.scope]):
                raise RuntimeError("Could not close the proposal")
        if self.sync:
            self.sync.sync(old.id, old.scope)
            self.sync.sync(updated.id, updated.scope)
        return updated
