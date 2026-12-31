from collections.abc import Sequence
from contextlib import AbstractContextManager
from datetime import datetime
from typing import Protocol
from uuid import UUID

from gpthub.memory.enums import (
    MemoryStatus,
    MemoryType,
)
from gpthub.memory.models import (
    MemoryKey,
    MemoryRecord,
    MemorySource,
    ScopeRef,
)


class MemoryRepository(Protocol):
    def transaction(
        self,
    ) -> AbstractContextManager[None]: ...

    def seen_message(self, key: str, revision: int) -> bool: ...

    def claim_message(self, key: str, revision: int) -> bool:
        """Atomically advance the revision in the same transaction as the facts."""
        ...

    def read_transaction(self) -> AbstractContextManager[None]: ...

    def get_many(
        self, ids: Sequence[UUID], *, scopes: Sequence[ScopeRef]
    ) -> dict[UUID, MemoryRecord]: ...

    def find_predicate(
        self,
        predicate: str,
        *,
        scopes: Sequence[ScopeRef],
        limit: int | None = None,
        active_only: bool = False,
    ) -> list[MemoryRecord]: ...

    def add(
        self,
        record: MemoryRecord,
    ) -> MemoryRecord: ...

    def update(
        self,
        record: MemoryRecord,
    ) -> MemoryRecord: ...

    def get(
        self,
        record_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> MemoryRecord | None: ...

    def list_records(
        self,
        *,
        scopes: Sequence[ScopeRef],
        statuses: Sequence[MemoryStatus] | None = None,
        memory_types: Sequence[MemoryType] | None = None,
        categories: Sequence[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[MemoryRecord]: ...

    def find_by_key(
        self,
        scope: ScopeRef,
        key: MemoryKey,
    ) -> list[MemoryRecord]: ...

    def find_by_hash(
        self,
        scope: ScopeRef,
        content_hash: str,
    ) -> list[MemoryRecord]: ...

    def get_versions(
        self,
        logical_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> list[MemoryRecord]: ...

    def add_source(
        self,
        source: MemorySource,
    ) -> MemorySource: ...

    def get_sources(
        self,
        record_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> list[MemorySource]: ...

    def delete(
        self,
        record_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> bool: ...

    def delete_logical(
        self,
        logical_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> int: ...

    def count(
        self,
        *,
        scopes: Sequence[ScopeRef],
        statuses: Sequence[MemoryStatus] | None = None,
    ) -> int: ...

    def mark_accessed(
        self,
        record_ids: Sequence[UUID],
        *,
        scopes: Sequence[ScopeRef],
        at: datetime,
    ) -> None: ...


class MemoryVectorStore(Protocol):
    @property
    def dimension(self) -> int: ...

    def upsert(
        self,
        record_id: UUID,
        vector: Sequence[float],
        scope: ScopeRef,
    ) -> None: ...

    def search(
        self,
        vector: Sequence[float],
        *,
        scopes: Sequence[ScopeRef],
        top_k: int = 10,
        min_score: float = -1.0,
    ) -> list[tuple[UUID, float]]: ...

    def delete(
        self,
        record_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> bool: ...

    def count(
        self,
        *,
        scopes: Sequence[ScopeRef],
    ) -> int: ...
