import unittest

from gpthub.memory import (
    create_memory_engine,
    MemoryConfig,
    MemoryAccessContext,
    MemoryQuery,
    ScopeRef,
)

from gpthub.memory.enums import (
    MemoryScope,
    MemoryMode,
    MemoryIntent,
    MemoryStatus,
)

from gpthub.memory.storage import (
    InMemoryRepository,
    InMemoryVectorStore,
)


class FakeEmbeddings:
    def embed(self, text):

        return [1.0, 0.0, 0.0]


class TestMemoryEngine(unittest.TestCase):
    def setUp(self):

        self.config = MemoryConfig()

        self.repository = InMemoryRepository()

        self.engine = create_memory_engine(
            repository=self.repository,
            config=self.config,
        )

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
            mode=MemoryMode.EXPLICIT,
        )

    def remember(self, text):

        return self.engine.remember(
            text,
            self.access,
            self.scope,
        )

    def inspect(self):

        return self.engine.inspect(self.access)

    def test_factory(self):

        self.assertIsNotNone(self.engine)

        self.assertIs(
            self.engine.repository,
            self.repository,
        )

        self.assertIs(
            self.engine.config,
            self.config,
        )

    def test_default_factory(self):

        engine = create_memory_engine()

        self.assertIsInstance(
            engine.repository,
            InMemoryRepository,
        )

    def test_remember(self):

        result = self.remember("Меня зовут Семён")

        self.assertEqual(result.saved_count, 1)

        self.assertEqual(
            self.inspect().total,
            1,
        )

    def test_observe_explicit(self):

        result = self.engine.observe(
            "Запомни, что меня зовут Семён",
            self.access,
            self.scope,
        )

        self.assertEqual(
            result.intent,
            MemoryIntent.REMEMBER,
        )

        self.assertEqual(result.saved_count, 1)

    def test_explicit_mode(self):

        result = self.engine.observe(
            "Меня зовут Семён",
            self.access,
            self.scope,
        )

        self.assertEqual(result.saved_count, 0)

        self.assertEqual(
            self.inspect().total,
            0,
        )

    def test_automatic_mode(self):

        self.access.mode = MemoryMode.AUTOMATIC

        result = self.engine.observe(
            "Меня зовут Семён",
            self.access,
            self.scope,
        )

        self.assertEqual(result.saved_count, 1)

    def test_duplicate(self):

        self.remember("Меня зовут Семён")

        self.access.message_id = "message-2"

        self.remember("Меня зовут Семён")

        self.assertEqual(
            self.inspect().total,
            1,
        )

    def test_recall(self):

        self.remember("Меня зовут Семён")

        result = self.engine.recall(
            MemoryQuery(text="Как меня зовут?"),
            self.access,
        )

        self.assertEqual(len(result.hits), 1)

        self.assertIn(
            "Семён",
            result.hits[0].record.content,
        )

    def test_correction(self):

        self.remember("Меня зовут Семён")

        self.access.message_id = "message-2"

        result = self.engine.correct(
            "Меня зовут Александр",
            self.access,
            self.scope,
        )

        self.assertEqual(result.saved_count, 1)

        records = self.inspect().records

        active = [record for record in records if record.status == MemoryStatus.ACTIVE]

        superseded = [
            record for record in records if record.status == MemoryStatus.SUPERSEDED
        ]

        self.assertEqual(len(active), 1)
        self.assertEqual(len(superseded), 1)

        self.assertEqual(active[0].version, 2)

        self.assertEqual(
            active[0].logical_id,
            superseded[0].logical_id,
        )

    def test_forget_all_versions(self):

        self.remember("Меня зовут Семён")

        self.access.message_id = "message-2"

        self.engine.correct(
            "Меня зовут Александр",
            self.access,
            self.scope,
        )

        record = self.inspect().records[0]

        result = self.engine.forget(
            record.logical_id,
            self.access,
        )

        self.assertTrue(result.success)

        self.assertEqual(
            result.deleted_records,
            2,
        )

        self.assertEqual(
            self.inspect().total,
            0,
        )

    def test_forget_intent_not_automatic(self):

        self.remember("Меня зовут Семён")

        result = self.engine.observe(
            "Забудь моё имя",
            self.access,
            self.scope,
        )

        self.assertEqual(
            result.intent,
            MemoryIntent.FORGET,
        )

        self.assertTrue(result.requires_action)

        self.assertEqual(
            self.inspect().total,
            1,
        )

    def test_suppression(self):

        self.access.mode = MemoryMode.AUTOMATIC

        result = self.engine.observe(
            "Не запоминай, что меня зовут Семён",
            self.access,
            self.scope,
        )

        self.assertEqual(
            result.intent,
            MemoryIntent.SUPPRESS,
        )

        self.assertEqual(result.saved_count, 0)

    def test_disabled_memory(self):

        self.remember("Меня зовут Семён")

        self.access.memory_enabled = False

        result = self.engine.recall(
            MemoryQuery(text="Как меня зовут?"),
            self.access,
        )

        self.assertEqual(result.hits, [])

        result = self.remember("Меня зовут Александр")

        self.assertEqual(result.saved_count, 0)

    def test_temporary_chat(self):

        self.access.is_saved_chat = False

        result = self.remember("Меня зовут Семён")

        self.assertEqual(result.saved_count, 0)

    def test_scope_isolation(self):

        self.remember("Меня зовут Семён")

        other_scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-2",
        )

        other_access = MemoryAccessContext(
            user_id="user-2",
            allowed_scopes=[other_scope],
            writable_scopes=[other_scope],
        )

        result = self.engine.recall(
            MemoryQuery(text="Как меня зовут?"),
            other_access,
        )

        self.assertEqual(result.hits, [])

        inspection = self.engine.inspect(other_access)

        self.assertEqual(inspection.total, 0)

    def test_read_does_not_increment_access(self):

        self.remember("Меня зовут Семён")

        self.engine.recall(
            MemoryQuery(text="Как меня зовут?"),
            self.access,
        )

        record = self.inspect().records[0]

        self.assertEqual(record.access_count, 0)

    def test_mark_used(self):

        self.remember("Меня зовут Семён")

        record = self.inspect().records[0]

        self.engine.mark_used(
            [record.id, record.id],
            self.access,
        )

        updated = self.inspect().records[0]

        self.assertEqual(updated.access_count, 1)

    def test_vector_factory(self):

        vectors = InMemoryVectorStore(dimension=3)

        engine = create_memory_engine(
            vector_store=vectors,
            embeddings=FakeEmbeddings(),
        )

        result = engine.remember(
            "Меня зовут Семён",
            self.access,
            self.scope,
        )

        self.assertEqual(result.saved_count, 1)

        self.assertEqual(
            vectors.count(scopes=[self.scope]),
            1,
        )

    def test_vector_without_embeddings(self):

        with self.assertRaises(ValueError):
            create_memory_engine(
                vector_store=InMemoryVectorStore(dimension=3),
            )

    def test_inspection_pagination(self):

        self.remember("Меня зовут Семён")

        self.access.message_id = "message-2"

        self.remember("Мне 19 лет")

        result = self.engine.inspect(
            self.access,
            limit=1,
        )

        self.assertEqual(result.total, 2)
        self.assertEqual(len(result.records), 1)
        self.assertTrue(result.has_more)


if __name__ == "__main__":
    unittest.main()
