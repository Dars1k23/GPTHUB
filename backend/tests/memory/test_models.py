import unittest

from datetime import timedelta
from uuid import uuid4

from pydantic import ValidationError

from gpthub.memory.enums import (
    MemoryType,
    MemoryScope,
    MemoryStatus,
    MemoryMode,
    Cardinality,
)

from gpthub.memory.models import (
    MemoryRecord,
    MemoryKey,
    ScopeRef,
    MemoryHit,
    MemoryAccessContext,
    MemoryQuery,
    utc_now,
)


class TestMemoryModels(unittest.TestCase):
    def setUp(self):
        self.scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-1",
        )

        self.record = MemoryRecord(
            owner_id="user-1",
            scope=self.scope,
            memory_type=MemoryType.SEMANTIC,
            category="identity",
            content="Пользователя зовут Семён",
            key=MemoryKey(
                subject="user",
                predicate="name",
                cardinality=Cardinality.SINGLE,
            ),
            value="Семён",
            normalized_value="семён",
            content_hash="test-hash",
        )

    def test_create_record(self):
        self.assertEqual(self.record.version, 1)
        self.assertEqual(self.record.value, "Семён")
        self.assertTrue(self.record.is_active())

    def test_score_validation(self):
        with self.assertRaises(ValidationError):
            self.record.importance = 1.5

    def test_expired_record(self):
        now = utc_now()

        record = MemoryRecord(
            owner_id="user-1",
            scope=self.scope,
            memory_type=MemoryType.EPISODIC,
            category="episode",
            content="Временное событие",
            content_hash="episode-hash",
            valid_from=now - timedelta(days=2),
            expires_at=now - timedelta(days=1),
        )

        self.assertFalse(record.is_active())

    def test_versioning(self):
        data = self.record.model_dump()

        data.update(
            id=uuid4(),
            version=2,
            supersedes_id=self.record.id,
            value="Сэм",
            content="Пользователя зовут Сэм",
            normalized_value="сэм",
            content_hash="new-hash",
        )

        updated = MemoryRecord.model_validate(data)

        self.assertEqual(
            updated.logical_id,
            self.record.logical_id,
        )

        self.assertNotEqual(
            updated.id,
            self.record.id,
        )

        self.assertEqual(updated.version, 2)

    def test_superseded_record(self):
        self.record.status = MemoryStatus.SUPERSEDED
        self.assertFalse(self.record.is_active())

    def test_utility(self):
        hit = MemoryHit(
            record=self.record,
            relevance=0.9,
            importance=0.8,
            freshness=1.0,
            confidence=0.95,
        )

        self.assertAlmostEqual(hit.utility, 0.89)

    def test_user_isolation(self):
        access = MemoryAccessContext(
            user_id="user-1",
            allowed_scopes=[self.scope],
            writable_scopes=[self.scope],
        )

        other_scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-2",
        )

        self.assertTrue(access.can_read(self.scope))
        self.assertTrue(access.can_write(self.scope))

        self.assertFalse(access.can_read(other_scope))
        self.assertFalse(access.can_write(other_scope))

    def test_disabled_memory(self):
        access = MemoryAccessContext(
            user_id="user-1",
            allowed_scopes=[self.scope],
            writable_scopes=[self.scope],
            mode=MemoryMode.OFF,
        )

        self.assertFalse(access.can_read(self.scope))
        self.assertFalse(access.can_write(self.scope))

    def test_serialization(self):
        payload = self.record.model_dump_json()

        restored = MemoryRecord.model_validate_json(payload)

        self.assertEqual(restored, self.record)

    def test_query_without_criteria(self):
        with self.assertRaises(ValueError):
            MemoryQuery()

    def test_structured_query_without_text(self):
        query = MemoryQuery(predicate="name")

        self.assertEqual(query.text, "")
        self.assertEqual(query.predicate, "name")

    def test_temporal_query_without_text(self):
        now = utc_now()

        query = MemoryQuery(as_of=now)

        self.assertEqual(query.text, "")
        self.assertEqual(query.as_of, now)


if __name__ == "__main__":
    unittest.main()
