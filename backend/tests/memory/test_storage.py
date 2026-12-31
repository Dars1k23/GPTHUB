import unittest

from datetime import timedelta
from uuid import uuid4

from gpthub.memory.enums import (
    MemoryType,
    MemoryScope,
    MemoryStatus,
)

from gpthub.memory.models import (
    MemoryRecord,
    MemoryKey,
    ScopeRef,
    utc_now,
)

from gpthub.memory.storage import (
    InMemoryRepository,
    InMemoryVectorStore,
)

from gpthub.memory.storage.errors import (
    MemoryAlreadyExistsError,
    MemoryIntegrityError,
    MemoryVectorError,
)


class TestRepository(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()

        self.scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-1",
        )

        self.other_scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-2",
        )

        self.record = MemoryRecord(
            owner_id="user-1",
            scope=self.scope,
            memory_type=MemoryType.SEMANTIC,
            category="identity",
            content="Имя пользователя — Семён",
            key=MemoryKey(
                subject="user",
                predicate="name",
            ),
            value="Семён",
            normalized_value="семён",
            content_hash="name-hash",
        )

    def test_add_and_get(self):
        self.repo.add(self.record)

        result = self.repo.get(
            self.record.id,
            scopes=[self.scope],
        )

        self.assertEqual(result, self.record)

    def test_duplicate_id(self):
        self.repo.add(self.record)

        with self.assertRaises(MemoryAlreadyExistsError):
            self.repo.add(self.record)

    def test_isolation(self):
        self.repo.add(self.record)

        result = self.repo.get(
            self.record.id,
            scopes=[self.other_scope],
        )

        self.assertIsNone(result)

    def test_empty_scopes(self):
        self.repo.add(self.record)

        self.assertEqual(
            self.repo.list_records(scopes=[]),
            [],
        )

    def test_copy_protection(self):
        self.repo.add(self.record)

        result = self.repo.get(
            self.record.id,
            scopes=[self.scope],
        )

        result.importance = 0.1

        original = self.repo.get(
            self.record.id,
            scopes=[self.scope],
        )

        self.assertEqual(
            original.importance,
            self.record.importance,
        )

    def test_find_by_key(self):
        self.repo.add(self.record)

        results = self.repo.find_by_key(
            self.scope,
            self.record.key,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0].id,
            self.record.id,
        )

    def test_find_by_hash(self):
        self.repo.add(self.record)

        results = self.repo.find_by_hash(
            self.scope,
            self.record.content_hash,
        )

        self.assertEqual(len(results), 1)

    def test_immutable_content(self):
        self.repo.add(self.record)

        modified = self.record.model_copy(deep=True)
        modified.value = "Другое имя"

        with self.assertRaises(MemoryIntegrityError):
            self.repo.update(modified)

    def test_transaction_rollback(self):
        with self.assertRaises(RuntimeError):
            with self.repo.transaction():
                self.repo.add(self.record)

                raise RuntimeError("Rollback")

        self.assertEqual(
            self.repo.count(scopes=[self.scope]),
            0,
        )

        self.assertEqual(
            self.repo.find_by_key(
                self.scope,
                self.record.key,
            ),
            [],
        )

    def test_version_chain(self):
        self.repo.add(self.record)

        now = max(
            utc_now(),
            self.record.valid_from + timedelta(microseconds=1),
        )

        previous = self.record.model_copy(deep=True)
        previous.status = MemoryStatus.SUPERSEDED
        previous.valid_to = now
        previous.updated_at = now

        data = self.record.model_dump()

        data.update(
            id=uuid4(),
            version=2,
            supersedes_id=self.record.id,
            content="Имя пользователя — Сэм",
            value="Сэм",
            normalized_value="сэм",
            content_hash="new-name-hash",
            valid_from=now,
            created_at=now,
            updated_at=now,
        )

        new_record = MemoryRecord.model_validate(data)

        with self.repo.transaction():
            self.repo.update(previous)
            self.repo.add(new_record)

        versions = self.repo.get_versions(
            self.record.logical_id,
            scopes=[self.scope],
        )

        self.assertEqual(len(versions), 2)
        self.assertEqual(versions[0].version, 2)
        self.assertEqual(versions[1].version, 1)
        self.assertTrue(versions[0].is_active())
        self.assertFalse(versions[1].is_active())

        deleted = self.repo.delete_logical(
            self.record.logical_id,
            scopes=[self.scope],
        )

        self.assertEqual(deleted, 2)

    def test_mark_accessed(self):
        self.repo.add(self.record)

        self.repo.mark_accessed(
            [self.record.id, self.record.id],
            scopes=[self.scope],
            at=utc_now(),
        )

        result = self.repo.get(
            self.record.id,
            scopes=[self.scope],
        )

        self.assertEqual(result.access_count, 1)
        self.assertIsNotNone(result.last_accessed_at)

    def test_delete(self):
        self.repo.add(self.record)

        deleted = self.repo.delete(
            self.record.id,
            scopes=[self.scope],
        )

        self.assertTrue(deleted)

        self.assertEqual(
            self.repo.count(scopes=[self.scope]),
            0,
        )

        self.assertEqual(
            self.repo.find_by_hash(
                self.scope,
                self.record.content_hash,
            ),
            [],
        )


class TestVectorStore(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryVectorStore(dimension=3)

        self.scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-1",
        )

        self.other_scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-2",
        )

    def test_similarity(self):
        first = uuid4()
        second = uuid4()
        third = uuid4()

        self.store.upsert(first, [1, 0, 0], self.scope)

        self.store.upsert(second, [1, 1, 0], self.scope)

        self.store.upsert(third, [-1, 0, 0], self.scope)

        results = self.store.search(
            [1, 0, 0],
            scopes=[self.scope],
        )

        self.assertEqual(results[0][0], first)
        self.assertAlmostEqual(results[0][1], 1.0)
        self.assertAlmostEqual(results[1][1], 0.70710678)
        self.assertAlmostEqual(results[2][1], -1.0)

    def test_vector_isolation(self):
        self.store.upsert(
            uuid4(),
            [1, 0, 0],
            self.other_scope,
        )

        results = self.store.search(
            [1, 0, 0],
            scopes=[self.scope],
        )

        self.assertEqual(results, [])

    def test_invalid_dimension(self):
        with self.assertRaises(MemoryVectorError):
            self.store.upsert(
                uuid4(),
                [1, 0],
                self.scope,
            )

    def test_zero_vector(self):
        with self.assertRaises(MemoryVectorError):
            self.store.upsert(
                uuid4(),
                [0, 0, 0],
                self.scope,
            )

    def test_non_finite_vector(self):
        with self.assertRaises(MemoryVectorError):
            self.store.upsert(
                uuid4(),
                [float("nan"), 0, 1],
                self.scope,
            )

    def test_upsert(self):
        record_id = uuid4()

        self.store.upsert(
            record_id,
            [1, 0, 0],
            self.scope,
        )

        self.store.upsert(
            record_id,
            [0, 1, 0],
            self.scope,
        )

        self.assertEqual(
            self.store.count(scopes=[self.scope]),
            1,
        )

        results = self.store.search(
            [0, 1, 0],
            scopes=[self.scope],
        )

        self.assertAlmostEqual(results[0][1], 1.0)

    def test_delete_vector(self):
        record_id = uuid4()

        self.store.upsert(
            record_id,
            [1, 0, 0],
            self.scope,
        )

        self.assertFalse(
            self.store.delete(
                record_id,
                scopes=[self.other_scope],
            )
        )

        self.assertTrue(
            self.store.delete(
                record_id,
                scopes=[self.scope],
            )
        )

        self.assertEqual(
            self.store.count(scopes=[self.scope]),
            0,
        )


if __name__ == "__main__":
    unittest.main()
