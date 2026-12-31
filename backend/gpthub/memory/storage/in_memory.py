from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from math import isfinite, sqrt
from threading import RLock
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
    utc_now,
)

from .errors import (
    MemoryAlreadyExistsError,
    MemoryIntegrityError,
    MemoryNotFoundError,
    MemoryVectorError,
)


def scope_key(scope: ScopeRef) -> tuple[str, str]:
    return (
        scope.scope_type.value,
        scope.scope_id,
    )


def semantic_key(
    scope: ScopeRef,
    key: MemoryKey,
) -> tuple:
    return (
        *scope_key(scope),
        key.subject,
        key.predicate,
        key.qualifier,
    )


class InMemoryRepository:
    def __init__(self):
        self._records: dict[UUID, MemoryRecord] = {}
        self._sources: dict[UUID, MemorySource] = {}

        self._events: dict[str, int] = {}
        self._predicates = defaultdict(set)
        self._logical_index = defaultdict(set)
        self._key_index = defaultdict(set)
        self._hash_index = defaultdict(set)

        self._lock = RLock()

    @staticmethod
    def _allowed(
        record: MemoryRecord,
        scopes: Sequence[ScopeRef],
    ) -> bool:
        return record.scope in scopes

    def _index(self, record: MemoryRecord) -> None:
        self._logical_index[record.logical_id].add(record.id)

        if record.key is not None:
            self._predicates[(*scope_key(record.scope), record.key.predicate)].add(
                record.id
            )
            self._key_index[semantic_key(record.scope, record.key)].add(record.id)

        self._hash_index[
            (
                *scope_key(record.scope),
                record.content_hash,
            )
        ].add(record.id)

    @staticmethod
    def _discard(index, key, record_id):
        if key not in index:
            return

        index[key].discard(record_id)

        if not index[key]:
            del index[key]

    def _deindex(self, record: MemoryRecord) -> None:
        self._discard(
            self._logical_index,
            record.logical_id,
            record.id,
        )

        if record.key is not None:
            self._discard(
                self._predicates,
                (*scope_key(record.scope), record.key.predicate),
                record.id,
            )
            self._discard(
                self._key_index,
                semantic_key(record.scope, record.key),
                record.id,
            )

        self._discard(
            self._hash_index,
            (
                *scope_key(record.scope),
                record.content_hash,
            ),
            record.id,
        )

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            # All public reads return copies and updates replace whole rows.
            # Only rebuild secondary indexes on rollback (including nested saves).
            snapshot = self._records.copy(), self._sources.copy(), self._events.copy()
            try:
                yield
            except BaseException:
                self._records, self._sources, self._events = snapshot
                for index in (
                    self._logical_index,
                    self._key_index,
                    self._hash_index,
                    self._predicates,
                ):
                    index.clear()
                for record in self._records.values():
                    self._index(record)
                raise

    def seen_message(self, key: str, revision: int) -> bool:
        with self._lock:
            return self._events.get(key, -1) >= revision

    def claim_message(self, key: str, revision: int) -> bool:
        with self._lock:
            if self._events.get(key, -1) >= revision:
                return False
            self._events[key] = revision
            return True

    def get_many(self, ids, *, scopes):
        with self._lock:
            return {
                i: row.model_copy(deep=True)
                for i in set(ids)
                if (row := self._records.get(i)) is not None and row.scope in scopes
            }

    def find_predicate(self, predicate, *, scopes, limit=None, active_only=False):
        with self._lock:
            ids = set()
            for scope in scopes:
                ids.update(self._predicates.get((*scope_key(scope), predicate), ()))
            now = utc_now()
            rows = [
                self._records[i]
                for i in ids
                if not active_only or self._records[i].is_active(now)
            ]
            rows.sort(key=lambda r: (r.pinned, r.updated_at, r.id), reverse=True)
            return [r.model_copy(deep=True) for r in rows[:limit]]

    @contextmanager
    def read_transaction(self):
        with self._lock:
            yield

    def _validate_sources(
        self,
        record: MemoryRecord,
    ) -> None:
        for source_id in record.source_ids:
            if source_id not in self._sources:
                raise MemoryIntegrityError(f"Unknown source: {source_id}")

    def _validate_version(
        self,
        record: MemoryRecord,
    ) -> None:
        versions = [
            self._records[record_id]
            for record_id in self._logical_index.get(record.logical_id, set())
        ]

        if any(item.version == record.version for item in versions):
            raise MemoryIntegrityError("Duplicate logical version")

        if record.version == 1:
            if versions:
                raise MemoryIntegrityError("Logical memory already exists")

            return

        previous = self._records.get(record.supersedes_id)

        if previous is None:
            raise MemoryIntegrityError("Previous version does not exist")

        if (
            previous.logical_id != record.logical_id
            or previous.version != record.version - 1
            or previous.scope != record.scope
            or previous.owner_id != record.owner_id
            or previous.key != record.key
            or previous.memory_type != record.memory_type
        ):
            raise MemoryIntegrityError("Invalid version chain")

        if previous.status != MemoryStatus.SUPERSEDED:
            raise MemoryIntegrityError("Previous version must be superseded")

        if previous.valid_to != record.valid_from:
            raise MemoryIntegrityError("Version validity intervals must meet")

    def add(
        self,
        record: MemoryRecord,
    ) -> MemoryRecord:
        with self._lock:
            if record.id in self._records:
                raise MemoryAlreadyExistsError(str(record.id))

            stored = MemoryRecord.model_validate(record.model_dump())

            self._validate_sources(stored)
            self._validate_version(stored)

            self._records[stored.id] = stored
            self._index(stored)

            return stored.model_copy(deep=True)

    def update(
        self,
        record: MemoryRecord,
    ) -> MemoryRecord:
        with self._lock:
            previous = self._records.get(record.id)

            if previous is None:
                raise MemoryNotFoundError(str(record.id))

            stored = MemoryRecord.model_validate(record.model_dump())

            immutable_fields = (
                "id",
                "logical_id",
                "owner_id",
                "scope",
                "memory_type",
                "category",
                "key",
                "value",
                "normalized_value",
                "content",
                "content_hash",
                "version",
                "supersedes_id",
                "created_at",
                "valid_from",
            )

            for field in immutable_fields:
                if getattr(previous, field) != getattr(stored, field):
                    raise MemoryIntegrityError(f"Immutable field: {field}")

            self._validate_sources(stored)

            self._records[stored.id] = stored

            return stored.model_copy(deep=True)

    def get(
        self,
        record_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> MemoryRecord | None:
        with self._lock:
            record = self._records.get(record_id)

            if record is None:
                return None

            if not self._allowed(record, scopes):
                return None

            return record.model_copy(deep=True)

    def list_records(
        self,
        *,
        scopes: Sequence[ScopeRef],
        statuses: Sequence[MemoryStatus] | None = None,
        memory_types: Sequence[MemoryType] | None = None,
        categories: Sequence[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        if offset < 0:
            raise ValueError("Invalid offset")

        if limit is not None and limit < 0:
            raise ValueError("Invalid limit")

        with self._lock:
            records = [
                record
                for record in self._records.values()
                if self._allowed(record, scopes)
                and (statuses is None or record.status in statuses)
                and (memory_types is None or record.memory_type in memory_types)
                and (categories is None or record.category in categories)
            ]

            records.sort(
                key=lambda record: (
                    record.updated_at,
                    str(record.id),
                ),
                reverse=True,
            )

            end = None if limit is None else offset + limit

            return [record.model_copy(deep=True) for record in records[offset:end]]

    def _resolve_ids(
        self,
        ids,
    ) -> list[MemoryRecord]:
        records = [self._records[record_id] for record_id in ids]

        records.sort(
            key=lambda record: (
                record.version,
                record.updated_at,
                str(record.id),
            ),
            reverse=True,
        )

        return [record.model_copy(deep=True) for record in records]

    def find_by_key(
        self,
        scope: ScopeRef,
        key: MemoryKey,
    ) -> list[MemoryRecord]:
        with self._lock:
            ids = self._key_index.get(
                semantic_key(scope, key),
                set(),
            )

            return self._resolve_ids(ids)

    def find_by_hash(
        self,
        scope: ScopeRef,
        content_hash: str,
    ) -> list[MemoryRecord]:
        with self._lock:
            ids = self._hash_index.get(
                (*scope_key(scope), content_hash),
                set(),
            )

            return self._resolve_ids(ids)

    def get_versions(
        self,
        logical_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> list[MemoryRecord]:
        with self._lock:
            ids = self._logical_index.get(
                logical_id,
                set(),
            )

            return [
                record
                for record in self._resolve_ids(ids)
                if self._allowed(record, scopes)
            ]

    def add_source(
        self,
        source: MemorySource,
    ) -> MemorySource:
        with self._lock:
            existing = self._sources.get(source.id)

            if existing is not None:
                if existing != source:
                    raise MemoryAlreadyExistsError(str(source.id))

                return existing.model_copy(deep=True)

            stored = MemorySource.model_validate(source.model_dump())

            self._sources[stored.id] = stored

            return stored.model_copy(deep=True)

    def get_sources(
        self,
        record_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> list[MemorySource]:
        with self._lock:
            record = self.get(
                record_id,
                scopes=scopes,
            )

            if record is None:
                return []

            return [
                self._sources[source_id].model_copy(deep=True)
                for source_id in record.source_ids
            ]

    def _remove(
        self,
        record: MemoryRecord,
    ) -> None:
        self._deindex(record)
        del self._records[record.id]

        referenced = {
            source_id
            for item in self._records.values()
            for source_id in item.source_ids
        }

        for source_id in record.source_ids:
            if source_id not in referenced:
                self._sources.pop(source_id, None)

    def delete(
        self,
        record_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> bool:
        with self._lock:
            record = self._records.get(record_id)

            if record is None or not self._allowed(record, scopes):
                return False

            if any(item.supersedes_id == record_id for item in self._records.values()):
                raise MemoryIntegrityError("Cannot break version chain")

            self._remove(record)

            return True

    def delete_logical(
        self,
        logical_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> int:
        with self.transaction():
            versions = self.get_versions(
                logical_id,
                scopes=scopes,
            )

            for record in versions:
                self._remove(record)

            return len(versions)

    def count(
        self,
        *,
        scopes: Sequence[ScopeRef],
        statuses: Sequence[MemoryStatus] | None = None,
    ) -> int:
        with self._lock:
            return sum(
                1
                for record in self._records.values()
                if self._allowed(record, scopes)
                and (statuses is None or record.status in statuses)
            )

    def mark_accessed(
        self,
        record_ids: Sequence[UUID],
        *,
        scopes: Sequence[ScopeRef],
        at: datetime,
    ) -> None:
        if at.tzinfo is None or at.utcoffset() is None:
            raise ValueError("Timestamp must be timezone-aware")

        with self.transaction():
            for record_id in set(record_ids):
                record = self.get(
                    record_id,
                    scopes=scopes,
                )

                if record is None:
                    continue

                record.access_count += 1

                if record.last_accessed_at is None or at > record.last_accessed_at:
                    record.last_accessed_at = at

                self.update(record)


class InMemoryVectorStore:
    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("Dimension must be positive")

        self._dimension = dimension

        self._vectors: dict[
            UUID,
            tuple[ScopeRef, tuple[float, ...]],
        ] = {}

        self._lock = RLock()

    @property
    def dimension(self) -> int:
        return self._dimension

    def _normalize(
        self,
        vector: Sequence[float],
    ) -> tuple[float, ...]:
        if len(vector) != self.dimension:
            raise MemoryVectorError(
                f"Expected dimension {self.dimension}, received {len(vector)}"
            )

        values = tuple(float(value) for value in vector)

        if not all(isfinite(value) for value in values):
            raise MemoryVectorError("Vector contains non-finite values")

        scale = max(abs(value) for value in values)

        if scale == 0:
            raise MemoryVectorError("Zero vector cannot be normalized")

        scaled = tuple(value / scale for value in values)

        norm = sqrt(sum(value * value for value in scaled))

        return tuple(value / norm for value in scaled)

    def upsert(
        self,
        record_id: UUID,
        vector: Sequence[float],
        scope: ScopeRef,
    ) -> None:
        normalized = self._normalize(vector)

        with self._lock:
            existing = self._vectors.get(record_id)

            if existing is not None and existing[0] != scope:
                raise MemoryIntegrityError("Cannot change vector scope")

            self._vectors[record_id] = (
                scope.model_copy(deep=True),
                normalized,
            )

    def search(
        self,
        vector: Sequence[float],
        *,
        scopes: Sequence[ScopeRef],
        top_k: int = 10,
        min_score: float = -1.0,
    ) -> list[tuple[UUID, float]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not -1.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between -1 and 1")

        query = self._normalize(vector)

        with self._lock:
            results = []

            for record_id, (
                scope,
                stored,
            ) in self._vectors.items():
                if scope not in scopes:
                    continue

                score = sum(a * b for a, b in zip(query, stored))

                score = max(-1.0, min(1.0, score))

                if score >= min_score:
                    results.append((record_id, score))

            results.sort(
                key=lambda item: (
                    -item[1],
                    str(item[0]),
                )
            )

            return results[:top_k]

    def delete(
        self,
        record_id: UUID,
        *,
        scopes: Sequence[ScopeRef],
    ) -> bool:
        with self._lock:
            existing = self._vectors.get(record_id)

            if existing is None or existing[0] not in scopes:
                return False

            del self._vectors[record_id]

            return True

    def count(
        self,
        *,
        scopes: Sequence[ScopeRef],
    ) -> int:
        with self._lock:
            return sum(1 for scope, _ in self._vectors.values() if scope in scopes)
