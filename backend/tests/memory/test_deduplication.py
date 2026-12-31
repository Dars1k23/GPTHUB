import unittest

from gpthub.memory.enums import (
    MemoryType,
    MemoryScope,
    MemoryStatus,
    MemorySourceType,
    ExtractionMethod,
)

from gpthub.memory.models import (
    MemoryRecord,
    MemoryCandidate,
    MemoryKey,
    MemorySource,
    ScopeRef,
)

from gpthub.memory.storage import (
    InMemoryRepository,
    InMemoryVectorStore,
)

from gpthub.memory.extraction.normalizer import (
    MemoryNormalizer,
)

from gpthub.memory.consolidation.deduplication import (
    DeduplicationEngine,
    MatchType,
)


class FakeEmbeddings:
    def __init__(self):
        self.calls = 0

    def embed(self, text):
        self.calls += 1
        return [1.0, 0.0, 0.0]


class BrokenEmbeddings:
    def embed(self, text):
        raise RuntimeError("Unavailable")


class TestDeduplication(unittest.TestCase):
    def setUp(self):

        self.scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-1",
        )

        self.other_scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-2",
        )

        self.repository = InMemoryRepository()

        self.vector_store = InMemoryVectorStore(dimension=3)

        self.embeddings = FakeEmbeddings()

        self.normalizer = MemoryNormalizer()

        self.engine = DeduplicationEngine(
            repository=self.repository,
            vector_store=self.vector_store,
            embeddings=self.embeddings,
        )

    def candidate(
        self,
        predicate,
        value,
        scope=None,
    ):

        candidate = MemoryCandidate(
            scope=scope or self.scope,
            memory_type=MemoryType.SEMANTIC,
            category="test",
            content=f"{predicate}: {value}",
            key=MemoryKey(
                subject="user",
                predicate=predicate,
            ),
            value=value,
            source=MemorySource(
                source_type=MemorySourceType.EXPLICIT,
                extraction_method=ExtractionMethod.MANUAL,
            ),
        )

        return self.normalizer.normalize(candidate)

    def save(
        self,
        memory,
        vector=None,
        status=MemoryStatus.ACTIVE,
    ):

        candidate = memory.candidate

        record = MemoryRecord(
            owner_id=candidate.scope.scope_id,
            scope=candidate.scope,
            memory_type=candidate.memory_type,
            category=candidate.category,
            content=candidate.content,
            key=memory.key,
            value=candidate.value,
            normalized_value=memory.normalized_value,
            content_hash=memory.content_hash,
            status=status,
        )

        self.repository.add(record)

        if vector is not None:
            self.vector_store.upsert(
                record.id,
                vector,
                record.scope,
            )

        return record

    def test_exact_duplicate(self):

        first = self.candidate(
            "programming_language",
            "Python",
        )

        record = self.save(first)

        second = self.candidate(
            "programming_language",
            "Питон",
        )

        result = self.engine.find(second)

        self.assertTrue(result.has_exact_match)

        self.assertEqual(
            result.exact[0].record.id,
            record.id,
        )

        self.assertEqual(
            result.exact[0].match_type,
            MatchType.EXACT,
        )

    def test_exact_skips_embeddings(self):

        memory = self.candidate("name", "Семён")

        self.save(memory)

        self.engine.find(memory)

        self.assertEqual(
            self.embeddings.calls,
            0,
        )

    def test_structured_conflict(self):

        self.save(self.candidate("context_window", 8192))

        result = self.engine.find(self.candidate("context_window", 16384))

        self.assertFalse(result.has_exact_match)

        self.assertTrue(result.has_structured_match)

    def test_multiple_values(self):

        self.save(self.candidate("interest", "Python"))

        result = self.engine.find(self.candidate("interest", "Philosophy"))

        self.assertFalse(result.has_structured_match)

    def test_semantic_match(self):

        record = self.save(
            self.candidate("interest", "ML"),
            vector=[1.0, 0.0, 0.0],
        )

        result = self.engine.find(self.candidate("project", "AI research"))

        self.assertTrue(result.has_semantic_match)

        self.assertEqual(
            result.semantic[0].record.id,
            record.id,
        )

    def test_semantic_below_threshold(self):

        self.save(
            self.candidate("interest", "ML"),
            vector=[0.0, 1.0, 0.0],
        )

        result = self.engine.find(self.candidate("project", "AI research"))

        self.assertFalse(result.has_semantic_match)

    def test_scope_isolation(self):

        self.save(
            self.candidate(
                "name",
                "Семён",
                scope=self.other_scope,
            ),
            vector=[1.0, 0.0, 0.0],
        )

        result = self.engine.find(self.candidate("name", "Семён"))

        self.assertFalse(result.has_exact_match)
        self.assertFalse(result.has_structured_match)
        self.assertFalse(result.has_semantic_match)

    def test_archived_record_ignored(self):

        memory = self.candidate("name", "Семён")

        self.save(
            memory,
            vector=[1.0, 0.0, 0.0],
            status=MemoryStatus.ARCHIVED,
        )

        result = self.engine.find(memory)

        self.assertFalse(result.has_exact_match)
        self.assertFalse(result.has_structured_match)
        self.assertFalse(result.has_semantic_match)

    def test_stale_vector(self):

        record = self.save(
            self.candidate("interest", "ML"),
            vector=[1.0, 0.0, 0.0],
        )

        self.repository.delete(
            record.id,
            scopes=[self.scope],
        )

        result = self.engine.find(self.candidate("project", "AI research"))

        self.assertFalse(result.has_semantic_match)

    def test_embedding_failure(self):

        engine = DeduplicationEngine(
            repository=self.repository,
            vector_store=self.vector_store,
            embeddings=BrokenEmbeddings(),
        )

        result = engine.find(self.candidate("name", "Семён"))

        self.assertTrue(result.degraded)

        self.assertFalse(result.has_semantic_match)

    def test_without_vector_store(self):

        engine = DeduplicationEngine(
            repository=self.repository,
        )

        memory = self.candidate("name", "Семён")

        self.save(memory)

        result = engine.find(memory)

        self.assertTrue(result.has_exact_match)

        self.assertFalse(result.degraded)


if __name__ == "__main__":
    unittest.main()
