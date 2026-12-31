"""Reconcile committed state. Failed jobs retain IDs and scope, never content."""

from threading import RLock
from uuid import UUID

from .models import ScopeRef
from .storage.protocols import MemoryRepository, MemoryVectorStore


class VectorSync:
    def __init__(
        self, repository: MemoryRepository, store: MemoryVectorStore | None, embeddings
    ):
        self.repository = repository
        self.store = store
        self.embeddings = embeddings
        self._lock = RLock()
        self._pending: dict[UUID, ScopeRef] = {}

    def sync(self, record_id: UUID, scope: ScopeRef) -> list[str]:
        if self.store is None:
            return []
        with self._lock:
            try:
                current = self.repository.get(record_id, scopes=[scope])
                if current is not None and current.is_active():
                    vector = self.embeddings.embed(current.content)
                    self.store.upsert(record_id, vector, scope)
                    # A forget or expiration may have committed during embedding.
                    current = self.repository.get(record_id, scopes=[scope])
                if current is None or not current.is_active():
                    self.store.delete(record_id, scopes=[scope])
                self._pending.pop(record_id, None)
                return []
            except Exception as exc:
                self._pending[record_id] = scope.model_copy(deep=True)
                return [f"vector_sync_failed:{type(exc).__name__}"]

    def defer(self, record_id, scope):
        with self._lock:
            self._pending[record_id] = scope.model_copy(deep=True)

    def retry(self, *, scopes, limit=50):
        with self._lock:
            jobs = [(i, s) for i, s in self._pending.items() if s in scopes][:limit]
        return [warning for i, s in jobs for warning in self.sync(i, s)]
