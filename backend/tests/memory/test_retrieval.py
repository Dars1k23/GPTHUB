import unittest

from datetime import timedelta

from gpthub.memory.enums import (
    MemoryType,
    MemoryScope,
    MemoryMode,
    MemoryStatus,
    SearchMethod,
)

from gpthub.memory.models import (
    MemoryRecord,
    MemoryKey,
    MemoryQuery,
    MemoryAccessContext,
    ScopeRef,
    utc_now,
)

from gpthub.memory.storage import (
    InMemoryRepository,
    InMemoryVectorStore,
)

from gpthub.memory.retrieval import (
    SearchHit,
    StructuredRetriever,
    BM25Retriever,
    DenseRetriever,
    TemporalRetriever,
    ReciprocalRankFusion,
    HybridRetriever,
    default_tokenizer,
)


class FakeEmbeddings:
    def embed(self, text):
        return [1.0, 0.0, 0.0]


class BrokenEmbeddings:
    def embed(self, text):
        raise RuntimeError("Unavailable")


class TestRetrieval(unittest.TestCase):
    def setUp(self):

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

        self.dense = DenseRetriever(
            vector_store=self.vectors,
            embeddings=FakeEmbeddings(),
        )

        self.retriever = HybridRetriever(
            repository=self.repository,
            dense=self.dense,
        )

    def save(
        self,
        content,
        predicate,
        value,
        scope=None,
        vector=None,
        status=MemoryStatus.ACTIVE,
        **kwargs,
    ):

        scope = scope or self.scope

        record = MemoryRecord(
            owner_id=scope.scope_id,
            scope=scope,
            memory_type=MemoryType.SEMANTIC,
            category="test",
            content=content,
            key=MemoryKey(
                subject="user",
                predicate=predicate,
            ),
            value=value,
            normalized_value=str(value),
            content_hash=content,
            status=status,
            **kwargs,
        )

        self.repository.add(record)

        if vector is not None:
            self.vectors.upsert(
                record.id,
                vector,
                scope,
            )

        return record

    def records(self):

        return self.repository.list_records(scopes=[self.scope])

    def test_structured(self):

        record = self.save(
            "Меня зовут Семён",
            "name",
            "Семён",
        )

        hits = StructuredRetriever().search(
            MemoryQuery(text="Как меня зовут?"),
            self.records(),
        )

        self.assertEqual(len(hits), 1)

        self.assertEqual(
            hits[0].record.id,
            record.id,
        )

    def test_explicit_predicate(self):

        self.save(
            "Контекст 16384",
            "context_window",
            16384,
        )

        result = self.retriever.retrieve(
            MemoryQuery(
                text="",
                predicate="context_window",
            ),
            self.access,
        )

        self.assertEqual(
            len(result.candidates),
            1,
        )

    def test_bm25(self):

        target = self.save(
            "Используем Qdrant для памяти",
            "vector_database",
            "Qdrant",
        )

        self.save(
            "Пользователь изучает философию",
            "interest",
            "Философия",
        )

        hits = BM25Retriever().search(
            MemoryQuery(text="Qdrant"),
            self.records(),
        )

        self.assertEqual(
            hits[0].record.id,
            target.id,
        )

        self.assertGreater(
            hits[0].score,
            0,
        )

    def test_bm25_no_match(self):

        self.save(
            "Пользователь изучает Python",
            "interest",
            "Python",
        )

        hits = BM25Retriever().search(
            MemoryQuery(text="PostgreSQL"),
            self.records(),
        )

        self.assertEqual(hits, [])

    def test_tokenizer(self):

        self.assertEqual(
            default_tokenizer("Python C++ C#"),
            ["python", "c++", "c#"],
        )

    def test_dense(self):

        target = self.save(
            "Разрабатываем GPTHUB",
            "project",
            "GPTHUB",
            vector=[1.0, 0.0, 0.0],
        )

        self.save(
            "Изучаем философию",
            "interest",
            "Философия",
            vector=[0.0, 1.0, 0.0],
        )

        hits = self.dense.search(
            MemoryQuery(text="Наш проект"),
            self.records(),
            [self.scope],
        )

        self.assertEqual(len(hits), 1)

        self.assertEqual(
            hits[0].record.id,
            target.id,
        )

    def test_rrf_formula(self):

        record = self.save(
            "Используем Python",
            "programming_language",
            "Python",
        )

        fusion = ReciprocalRankFusion(k=60)

        result = fusion.fuse(
            {
                SearchMethod.LEXICAL: [
                    SearchHit(
                        record,
                        SearchMethod.LEXICAL,
                        5.0,
                    )
                ],
                SearchMethod.DENSE: [
                    SearchHit(
                        record,
                        SearchMethod.DENSE,
                        0.9,
                    )
                ],
            }
        )

        self.assertEqual(len(result), 1)

        self.assertAlmostEqual(
            result[0].fusion_score,
            2 / 61,
        )

    def test_rrf_duplicate(self):

        record = self.save(
            "Python",
            "interest",
            "Python",
        )

        hit = SearchHit(
            record,
            SearchMethod.LEXICAL,
            3.0,
        )

        result = ReciprocalRankFusion().fuse(
            {
                SearchMethod.LEXICAL: [hit, hit],
            }
        )

        self.assertAlmostEqual(
            result[0].fusion_score,
            1 / 61,
        )

    def test_hybrid(self):

        target = self.save(
            "Используем Qdrant",
            "vector_database",
            "Qdrant",
            vector=[1.0, 0.0, 0.0],
        )

        result = self.retriever.retrieve(
            MemoryQuery(text="Какая векторная база Qdrant?"),
            self.access,
        )

        self.assertEqual(
            result.candidates[0].record.id,
            target.id,
        )

        self.assertEqual(
            len(result.candidates[0].methods),
            3,
        )

    def test_scope_isolation(self):

        self.save(
            "Чужой секретный проект",
            "project",
            "Secret",
            scope=self.other_scope,
            vector=[1.0, 0.0, 0.0],
        )

        result = self.retriever.retrieve(
            MemoryQuery(text="Secret"),
            self.access,
        )

        self.assertEqual(
            result.candidates,
            [],
        )

    def test_requested_unauthorized_scope(self):

        self.save(
            "Чужое имя",
            "name",
            "Alex",
            scope=self.other_scope,
        )

        result = self.retriever.retrieve(
            MemoryQuery(
                text="Alex",
                scopes=[self.other_scope],
            ),
            self.access,
        )

        self.assertEqual(result.candidates, [])

    def test_pending_excluded(self):

        self.save(
            "Python",
            "interest",
            "Python",
            status=MemoryStatus.PENDING,
            vector=[1.0, 0.0, 0.0],
        )

        result = self.retriever.retrieve(
            MemoryQuery(text="Python"),
            self.access,
        )

        self.assertEqual(result.candidates, [])

    def test_expired_excluded(self):

        now = utc_now()

        self.save(
            "Python",
            "interest",
            "Python",
            valid_from=now - timedelta(days=2),
            expires_at=now - timedelta(days=1),
        )

        result = self.retriever.retrieve(
            MemoryQuery(text="Python"),
            self.access,
        )

        self.assertEqual(result.candidates, [])

    def test_historical_query(self):

        now = utc_now()

        record = self.save(
            "Старый контекст 8192",
            "context_window",
            8192,
            status=MemoryStatus.SUPERSEDED,
            valid_from=now - timedelta(days=10),
            valid_to=now - timedelta(days=5),
        )

        result = self.retriever.retrieve(
            MemoryQuery(
                text="Контекст 8192",
                as_of=now - timedelta(days=7),
            ),
            self.access,
        )

        self.assertEqual(
            result.candidates[0].record.id,
            record.id,
        )

    def test_temporal(self):

        now = utc_now()

        self.save(
            "Старый контекст",
            "context_window",
            8192,
            valid_from=now - timedelta(days=10),
            valid_to=now - timedelta(days=5),
        )

        hits = TemporalRetriever().search(
            MemoryQuery(
                text="",
                as_of=now - timedelta(days=7),
            ),
            self.records(),
        )

        self.assertEqual(len(hits), 1)

    def test_dense_failure(self):

        self.save(
            "Используем Python",
            "programming_language",
            "Python",
        )

        retriever = HybridRetriever(
            repository=self.repository,
            dense=DenseRetriever(
                self.vectors,
                BrokenEmbeddings(),
            ),
        )

        result = retriever.retrieve(
            MemoryQuery(text="Python"),
            self.access,
        )

        self.assertTrue(result.diagnostics.degraded)

        self.assertEqual(
            len(result.candidates),
            1,
        )

    def test_disabled_memory(self):

        self.access.memory_enabled = False

        self.save(
            "Python",
            "interest",
            "Python",
        )

        result = self.retriever.retrieve(
            MemoryQuery(text="Python"),
            self.access,
        )

        self.assertEqual(result.candidates, [])

    def test_temporary_chat(self):

        self.access.is_saved_chat = False

        self.save(
            "Python",
            "interest",
            "Python",
        )

        result = self.retriever.retrieve(
            MemoryQuery(text="Python"),
            self.access,
        )

        self.assertEqual(result.candidates, [])


if __name__ == "__main__":
    unittest.main()
