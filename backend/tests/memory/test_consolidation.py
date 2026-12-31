import unittest

from gpthub.memory.enums import (
    MemoryType,
    MemoryScope,
    MemoryMode,
    MemoryStatus,
    MemoryOperation,
    MemorySourceType,
    ExtractionMethod,
    VerificationStatus,
)

from gpthub.memory.models import (
    MemoryCandidate,
    MemoryKey,
    MemorySource,
    MemoryAccessContext,
    ScopeRef,
)

from gpthub.memory.storage import (
    InMemoryRepository,
    InMemoryVectorStore,
)

from gpthub.memory.extraction.normalizer import (
    MemoryNormalizer,
)

from gpthub.memory.consolidation import (
    DeduplicationEngine,
    ConflictResolver,
    MemoryConsolidator,
    SemanticRelation,
)


class FakeEmbeddings:
    def embed(self, text):
        return [1.0, 0.0, 0.0]


class FakeComparator:
    def __init__(self, relation):
        self.relation = relation

    def compare(self, existing, incoming):
        return self.relation


class TestConsolidation(unittest.TestCase):
    def setUp(self):

        self.scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-1",
        )

        self.access = MemoryAccessContext(
            user_id="user-1",
            chat_id="chat-1",
            message_id="message-1",
            allowed_scopes=[self.scope],
            writable_scopes=[self.scope],
            mode=MemoryMode.AUTOMATIC,
        )

        self.repository = InMemoryRepository()

        self.vector_store = InMemoryVectorStore(dimension=3)

        self.embeddings = FakeEmbeddings()

        self.normalizer = MemoryNormalizer()

        self.deduplicator = DeduplicationEngine(
            repository=self.repository,
            vector_store=self.vector_store,
            embeddings=self.embeddings,
        )

        self.engine = MemoryConsolidator(
            repository=self.repository,
            deduplicator=self.deduplicator,
            vector_store=self.vector_store,
            embeddings=self.embeddings,
        )

        self.message_counter = 0

    def memory(
        self,
        predicate,
        value,
        explicit=False,
        confidence=0.95,
        pinned=False,
    ):

        self.message_counter += 1

        spec = self.normalizer.registry.get(predicate)

        candidate = MemoryCandidate(
            scope=self.scope,
            memory_type=MemoryType.SEMANTIC,
            category=spec.category,
            content=f"{predicate}: {value}",
            key=MemoryKey(
                subject="user",
                predicate=predicate,
                cardinality=spec.cardinality,
            ),
            value=value,
            confidence=confidence,
            importance=spec.importance,
            stability=spec.stability,
            pinned=pinned,
            verification_status=(
                VerificationStatus.CONFIRMED
                if explicit
                else VerificationStatus.UNVERIFIED
            ),
            source=MemorySource(
                source_type=(
                    MemorySourceType.EXPLICIT
                    if explicit
                    else MemorySourceType.USER_MESSAGE
                ),
                extraction_method=(ExtractionMethod.RULE_BASED),
                actor_id="user-1",
                chat_id="chat-1",
                message_id=(f"message-{self.message_counter}"),
                evidence=f"{predicate}: {value}",
                confidence=confidence,
            ),
        )

        return self.normalizer.normalize(candidate)

    def save(self, predicate, value, **kwargs):

        memory = self.memory(
            predicate,
            value,
            **kwargs,
        )

        return self.engine.consolidate(
            memory,
            self.access,
        )

    def records(self, statuses=None):

        return self.repository.list_records(
            scopes=[self.scope],
            statuses=statuses,
        )

    def test_create(self):

        result = self.save("name", "Семён")

        self.assertTrue(result.success)

        self.assertEqual(
            result.operation,
            MemoryOperation.CREATE,
        )

        self.assertEqual(len(self.records()), 1)

    def test_reinforce(self):

        first = self.save(
            "programming_language",
            "Python",
        )

        second = self.save(
            "programming_language",
            "Питон",
        )

        self.assertTrue(second.success)

        self.assertEqual(
            second.operation,
            MemoryOperation.REINFORCE,
        )

        self.assertEqual(
            first.record_id,
            second.record_id,
        )

        self.assertEqual(len(self.records()), 1)

        self.assertEqual(
            len(self.records()[0].source_ids),
            2,
        )

    def test_idempotent_retry(self):

        memory = self.memory("name", "Семён")

        self.engine.consolidate(
            memory,
            self.access,
        )

        self.engine.consolidate(
            memory,
            self.access,
        )

        self.assertEqual(len(self.records()), 1)

        self.assertEqual(
            len(self.records()[0].source_ids),
            1,
        )

    def test_multiple_interests(self):

        self.save("interest", "ML")

        self.save("interest", "Philosophy")

        self.assertEqual(
            len(self.records()),
            2,
        )

    def test_explicit_update(self):

        first = self.save(
            "context_window",
            8192,
            explicit=True,
        )

        second = self.save(
            "context_window",
            16384,
            explicit=True,
        )

        self.assertTrue(second.success)

        self.assertEqual(
            second.operation,
            MemoryOperation.SUPERSEDE,
        )

        self.assertEqual(
            first.logical_id,
            second.logical_id,
        )

        self.assertNotEqual(
            first.record_id,
            second.record_id,
        )

        versions = self.repository.get_versions(
            first.logical_id,
            scopes=[self.scope],
        )

        self.assertEqual(len(versions), 2)

        self.assertEqual(versions[0].version, 2)

        self.assertEqual(
            versions[0].value,
            16384,
        )

        self.assertEqual(
            versions[1].status,
            MemoryStatus.SUPERSEDED,
        )

        self.assertEqual(
            versions[1].valid_to,
            versions[0].valid_from,
        )

    def test_confirmed_conflict(self):

        self.save(
            "name",
            "Семён",
            explicit=True,
        )

        result = self.save(
            "name",
            "Александр",
        )

        self.assertEqual(
            result.operation,
            MemoryOperation.PENDING,
        )

        self.assertEqual(
            len(self.records([MemoryStatus.ACTIVE])),
            1,
        )

    def test_pinned_conflict(self):

        self.save(
            "context_window",
            8192,
            pinned=True,
        )

        result = self.save(
            "context_window",
            16384,
            explicit=True,
        )

        self.assertEqual(
            result.operation,
            MemoryOperation.PENDING,
        )

    def test_mutable_property(self):

        self.save(
            "context_window",
            8192,
        )

        result = self.save(
            "context_window",
            16384,
        )

        self.assertEqual(
            result.operation,
            MemoryOperation.SUPERSEDE,
        )

    def test_review_required(self):

        memory = self.memory(
            "interest",
            "ML",
        )

        result = self.engine.consolidate(
            memory,
            self.access,
            requires_review=True,
        )

        self.assertEqual(
            result.operation,
            MemoryOperation.PENDING,
        )

        self.assertEqual(
            self.records()[0].status,
            MemoryStatus.PENDING,
        )

    def test_vector_index(self):

        self.save("name", "Семён")

        self.assertEqual(
            self.vector_store.count(scopes=[self.scope]),
            1,
        )

    def test_vector_replacement(self):

        self.save(
            "context_window",
            8192,
            explicit=True,
        )

        self.save(
            "context_window",
            16384,
            explicit=True,
        )

        self.assertEqual(
            self.vector_store.count(scopes=[self.scope]),
            1,
        )

    def test_pending_not_indexed(self):

        memory = self.memory(
            "interest",
            "ML",
        )

        self.engine.consolidate(
            memory,
            self.access,
            requires_review=True,
        )

        self.assertEqual(
            self.vector_store.count(scopes=[self.scope]),
            0,
        )

    def test_unauthorized_write(self):

        self.access.writable_scopes = []

        result = self.save(
            "name",
            "Семён",
        )

        self.assertFalse(result.success)

        self.assertEqual(
            len(self.records()),
            0,
        )

    def test_semantic_similarity_not_enough(self):

        self.save("interest", "Python")

        result = self.save(
            "interest",
            "Philosophy",
        )

        self.assertEqual(
            result.operation,
            MemoryOperation.CREATE,
        )

    def test_semantic_equivalence(self):

        self.engine.resolver = ConflictResolver(
            comparator=FakeComparator(SemanticRelation.EQUIVALENT)
        )

        self.save(
            "preference",
            "Краткие ответы",
        )

        result = self.save(
            "preference",
            "Лаконичные ответы",
        )

        self.assertEqual(
            result.operation,
            MemoryOperation.REINFORCE,
        )

    def test_semantic_contradiction(self):

        self.engine.resolver = ConflictResolver(
            comparator=FakeComparator(SemanticRelation.CONTRADICTORY)
        )

        self.save(
            "preference",
            "Люблю Python",
        )

        result = self.save(
            "preference",
            "Не люблю Python",
        )

        self.assertEqual(
            result.operation,
            MemoryOperation.PENDING,
        )


if __name__ == "__main__":
    unittest.main()
