from dataclasses import dataclass, field
from uuid import UUID

from gpthub.memory.models import (
    MemoryAccessContext,
)
from gpthub.memory.storage.protocols import (
    MemoryRepository,
    MemoryVectorStore,
)


@dataclass(slots=True)
class ForgetResult:
    logical_id: UUID

    deleted_records: int = 0
    deleted_vectors: int = 0

    authorized: bool = False
    cleanup_required: bool = False

    failed_vector_ids: list[UUID] = field(default_factory=list)

    warnings: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:

        return (
            self.authorized and self.deleted_records > 0 and not self.cleanup_required
        )


class ForgettingEngine:
    def __init__(
        self,
        repository: MemoryRepository,
        vector_store: MemoryVectorStore | None = None,
        sync=None,
    ):

        self.sync = sync
        self.repository = repository
        self.vector_store = vector_store

    @staticmethod
    def writable_scopes(
        access: MemoryAccessContext,
    ):

        if access.is_system_task or not access.is_saved_chat:
            return []

        return [
            scope
            for scope in access.writable_scopes
            if scope in access.allowed_scopes and access.owns_scope(scope)
        ]

    def forget(
        self,
        logical_id: UUID,
        access: MemoryAccessContext,
    ) -> ForgetResult:

        result = ForgetResult(logical_id=logical_id)

        scopes = self.writable_scopes(access)

        if not scopes:
            result.warnings.append("forget_not_authorized")

            return result

        with self.repository.transaction():
            versions = self.repository.get_versions(
                logical_id,
                scopes=scopes,
            )

            if not versions:
                return result

            result.authorized = True
            ids = {str(r.id) for r in versions}
            # A pending replacement must not become confirmable after its target is forgotten.
            for row in self.repository.list_records(scopes=[versions[0].scope]):
                if row.metadata.get(
                    "conflict_target_id"
                ) in ids and row.status.value in ("pending", "invalidated", "expired"):
                    self.repository.delete(row.id, scopes=[row.scope])
                elif ids.intersection(row.metadata.get("related_ids", [])):
                    row.metadata["related_ids"] = [
                        i for i in row.metadata["related_ids"] if i not in ids
                    ]
                    self.repository.update(row)

            result.deleted_records = self.repository.delete_logical(
                logical_id,
                scopes=scopes,
            )

            if result.deleted_records != len(versions):
                raise RuntimeError("Incomplete logical deletion")

        if self.vector_store is None:
            return result

        for record in versions:
            try:
                deleted = self.vector_store.delete(
                    record.id,
                    scopes=[record.scope],
                )

                if deleted:
                    result.deleted_vectors += 1

            except Exception as error:
                if self.sync:
                    self.sync.defer(record.id, record.scope)
                result.cleanup_required = True

                result.failed_vector_ids.append(record.id)

                result.warnings.append(f"vector_cleanup_failed:{type(error).__name__}")

        return result
