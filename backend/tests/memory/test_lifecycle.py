import unittest

from datetime import timedelta

from gpthub.memory.config import MemoryConfig

from gpthub.memory.enums import (
    MemoryScope,
    MemoryType,
    MemoryStatus,
    MemoryMode,
    VerificationStatus,
)

from gpthub.memory.models import (
    MemoryRecord,
    MemoryKey,
    MemoryAccessContext,
    ScopeRef,
    utc_now,
)

from gpthub.memory.storage import (
    InMemoryRepository,
    InMemoryVectorStore,
)

from gpthub.memory.lifecycle import (
    MemoryTransitions,
    InvalidMemoryTransition,
    ExpirationEngine,
    ForgettingEngine,
    MemoryMaintenance,
)


class BrokenVectorStore(InMemoryVectorStore):
    def delete(self, record_id, *, scopes):
        raise RuntimeError("Unavailable")


class TestLifecycle(unittest.TestCase):
    def setUp(self):

        self.now = utc_now()

        self.scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-1",
        )

        self.other_scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-2",
        )

        self.access = MemoryAccessContext(
            user_id="user-1",
            allowed_scopes=[self.scope],
            writable_scopes=[self.scope],
            mode=MemoryMode.AUTOMATIC,
        )

        self.repository = InMemoryRepository()

        self.vectors = InMemoryVectorStore(dimension=3)

        self.config = MemoryConfig()

        self.expiration = ExpirationEngine()

        self.maintenance = MemoryMaintenance(
            self.repository,
            self.config,
        )

        self.forgetting = ForgettingEngine(
            self.repository,
            self.vectors,
        )

    def save(
        self,
        content="GPTHUB",
        status=MemoryStatus.ACTIVE,
        age=0,
        scope=None,
        importance=0.4,
        pinned=False,
        vector=False,
        **kwargs,
    ):

        scope = scope or self.scope

        created = self.now - timedelta(days=age)

        record = MemoryRecord(
            owner_id=scope.scope_id,
            scope=scope,
            memory_type=MemoryType.SEMANTIC,
            category="project_state",
            content=content,
            key=MemoryKey(
                subject="user",
                predicate="project_state",
            ),
            value=content,
            normalized_value=content,
            content_hash=content,
            status=status,
            importance=importance,
            pinned=pinned,
            created_at=created,
            updated_at=created,
            valid_from=created,
            **kwargs,
        )

        self.repository.add(record)

        if vector:
            self.vectors.upsert(
                record.id,
                [1.0, 0.0, 0.0],
                scope,
            )

        return record

    def get(self, record):

        return self.repository.get(
            record.id,
            scopes=[record.scope],
        )

    def test_allowed_transition(self):

        self.assertTrue(
            MemoryTransitions.can_transition(
                MemoryStatus.PENDING,
                MemoryStatus.ACTIVE,
            )
        )

    def test_invalid_transition(self):

        with self.assertRaises(InvalidMemoryTransition):
            MemoryTransitions.validate(
                MemoryStatus.SUPERSEDED,
                MemoryStatus.ACTIVE,
            )

    def test_expiration(self):

        record = self.save(
            age=10,
            expires_at=self.now - timedelta(days=1),
        )

        self.assertTrue(self.expiration.should_expire(record, self.now))

    def test_no_deadline(self):

        record = self.save(age=1000)

        self.assertFalse(self.expiration.should_expire(record, self.now))

    def test_future_deadline(self):

        record = self.save(expires_at=self.now + timedelta(days=1))

        self.assertFalse(self.expiration.should_expire(record, self.now))

    def test_expiration_boundary(self):

        record = self.save(
            age=1,
            expires_at=self.now,
        )

        self.assertTrue(self.expiration.should_expire(record, self.now))

    def test_maintenance_expiration(self):

        record = self.save(
            age=10,
            expires_at=self.now - timedelta(days=1),
        )

        result = self.maintenance.maintain(self.access, self.now)

        self.assertEqual(result.expired, 1)

        self.assertEqual(
            self.get(record).status,
            MemoryStatus.EXPIRED,
        )

    def test_maintenance_idempotency(self):

        self.save(
            age=10,
            expires_at=self.now - timedelta(days=1),
        )

        self.maintenance.maintain(self.access, self.now)

        result = self.maintenance.maintain(self.access, self.now)

        self.assertEqual(result.expired, 0)

    def test_archive_disabled(self):

        record = self.save(age=1000)

        result = self.maintenance.maintain(self.access, self.now)

        self.assertEqual(result.archived, 0)

        self.assertEqual(
            self.get(record).status,
            MemoryStatus.ACTIVE,
        )

    def test_auto_archive(self):

        self.config.auto_archive_enabled = True

        record = self.save(age=1000)

        result = self.maintenance.maintain(self.access, self.now)

        self.assertEqual(result.archived, 1)

        self.assertEqual(
            self.get(record).status,
            MemoryStatus.ARCHIVED,
        )

    def test_pinned_not_archived(self):

        self.config.auto_archive_enabled = True

        record = self.save(
            age=1000,
            pinned=True,
        )

        self.maintenance.maintain(self.access, self.now)

        self.assertEqual(
            self.get(record).status,
            MemoryStatus.ACTIVE,
        )

    def test_important_not_archived(self):

        self.config.auto_archive_enabled = True

        record = self.save(
            age=1000,
            importance=0.95,
        )

        self.maintenance.maintain(self.access, self.now)

        self.assertEqual(
            self.get(record).status,
            MemoryStatus.ACTIVE,
        )

    def test_confirm(self):

        record = self.save(status=MemoryStatus.PENDING)

        confirmed = self.maintenance.confirm(
            record.id,
            self.access,
        )

        self.assertEqual(
            confirmed.status,
            MemoryStatus.ACTIVE,
        )

        self.assertEqual(
            confirmed.verification_status,
            VerificationStatus.CONFIRMED,
        )

    def test_confirm_conflict(self):

        self.save(content="Old")

        pending = self.save(
            content="New",
            status=MemoryStatus.PENDING,
        )

        result = self.maintenance.confirm(
            pending.id,
            self.access,
        )

        self.assertIsNone(result)

    def test_reject(self):

        record = self.save(status=MemoryStatus.PENDING)

        rejected = self.maintenance.reject(
            record.id,
            self.access,
        )

        self.assertEqual(
            rejected.status,
            MemoryStatus.INVALIDATED,
        )

        self.assertEqual(
            rejected.verification_status,
            VerificationStatus.REJECTED,
        )

    def test_restore(self):

        record = self.save(status=MemoryStatus.ARCHIVED)

        restored = self.maintenance.restore(
            record.id,
            self.access,
        )

        self.assertEqual(
            restored.status,
            MemoryStatus.ACTIVE,
        )

    def test_restore_conflict(self):

        archived = self.save(
            content="Old",
            status=MemoryStatus.ARCHIVED,
        )

        self.save(content="New")

        restored = self.maintenance.restore(
            archived.id,
            self.access,
        )

        self.assertIsNone(restored)

    def test_forget(self):

        record = self.save(vector=True)

        result = self.forgetting.forget(
            record.logical_id,
            self.access,
        )

        self.assertTrue(result.success)

        self.assertEqual(result.deleted_records, 1)

        self.assertEqual(result.deleted_vectors, 1)

        self.assertIsNone(self.get(record))

    def test_forget_when_disabled(self):

        record = self.save()

        self.access.memory_enabled = False
        self.access.mode = MemoryMode.OFF

        result = self.forgetting.forget(
            record.logical_id,
            self.access,
        )

        self.assertTrue(result.success)

    def test_forget_unauthorized(self):

        record = self.save(scope=self.other_scope)

        result = self.forgetting.forget(
            record.logical_id,
            self.access,
        )

        self.assertFalse(result.success)

        self.assertIsNotNone(self.get(record))

    def test_forget_read_only_scope(self):

        record = self.save()

        self.access.writable_scopes = []

        result = self.forgetting.forget(
            record.logical_id,
            self.access,
        )

        self.assertFalse(result.success)

    def test_vector_cleanup_failure(self):

        record = self.save()

        engine = ForgettingEngine(
            self.repository,
            BrokenVectorStore(dimension=3),
        )

        result = engine.forget(
            record.logical_id,
            self.access,
        )

        self.assertTrue(result.cleanup_required)

        self.assertFalse(result.success)

        self.assertIsNone(self.get(record))

    def test_maintenance_scope_isolation(self):

        record = self.save(
            scope=self.other_scope,
            age=10,
            expires_at=self.now - timedelta(days=1),
        )

        self.maintenance.maintain(self.access, self.now)

        self.assertEqual(
            self.get(record).status,
            MemoryStatus.ACTIVE,
        )


if __name__ == "__main__":
    unittest.main()
