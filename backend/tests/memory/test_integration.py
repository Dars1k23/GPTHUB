import unittest

from gpthub.memory import (
    create_memory_engine,
    MemoryAccessContext,
    MemoryQuery,
    ScopeRef,
)
from gpthub.chat.token_budget import TokenBudgetConfig

from gpthub.rag.context_builder import (
    ContextResult,
    ContextFragment,
    ContextMatch,
    SourceReference,
)
from gpthub.memory.enums import (
    MemoryScope,
    MemoryMode,
    MemoryStatus,
)

from gpthub.memory.storage import (
    InMemoryRepository,
    InMemoryVectorStore,
)

from gpthub.chat.context_pipeline import ContextPipeline
from gpthub.chat.messages import Message, parse_messages


class FakeEmbeddings:
    def embed(self, text):
        return [1.0, 0.0, 0.0]


class FailingVectorStore(InMemoryVectorStore):
    def search(self, *args, **kwargs):
        raise RuntimeError("Vector store unavailable")


class TestMemoryIntegration(unittest.TestCase):
    def setUp(self):

        self.repository = InMemoryRepository()

        self.engine = create_memory_engine(
            repository=self.repository,
        )

        self.pipeline = ContextPipeline()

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

        result = self.engine.remember(
            text,
            self.access,
            self.scope,
        )

        self.assertEqual(
            result.saved_count,
            1,
            result.warnings,
        )

        return result

    def prepare(
        self,
        query,
        *,
        access=None,
        memory_query=None,
    ):

        if access is None:
            access = self.access

        memory_result = self.engine.recall(
            memory_query or MemoryQuery(text=query),
            access,
        )
        turn = parse_messages(
            [
                Message(
                    role="user",
                    content=query,
                ),
            ]
        )

        return self.pipeline.prepare(
            query=query,
            turn=turn,
            rag_result=None,
            system_prompt="Ты полезный ассистент.",
            memory_result=memory_result,
            include_legacy_profile=False,
        )

    @staticmethod
    def prompt(prepared):

        return "\n".join(message["content"] for message in prepared.assembly.messages)

    def records(self):

        return self.engine.inspect(self.access).records

    def test_remember_recall_context(self):

        self.remember("Меня зовут Семён")

        prepared = self.prepare("Как меня зовут?")

        self.assertIn(
            "Семён",
            self.prompt(prepared),
        )

        self.assertEqual(
            len(prepared.selected_memory_ids),
            1,
        )

    def test_context_does_not_modify_memory(self):

        self.remember("Меня зовут Семён")

        self.prepare("Как меня зовут?")

        record = self.records()[0]

        self.assertEqual(
            record.access_count,
            0,
        )

    def test_selected_memory_usage(self):

        self.remember("Меня зовут Семён")

        prepared = self.prepare("Как меня зовут?")

        self.engine.mark_used(
            prepared.selected_memory_ids,
            self.access,
        )

        record = self.records()[0]

        self.assertEqual(
            record.access_count,
            1,
        )

    def test_only_selected_records_marked(self):

        self.remember("Меня зовут Семён")

        self.access.message_id = "message-2"

        self.remember("Мне 19 лет")

        prepared = self.prepare(
            "Как меня зовут?",
            memory_query=MemoryQuery(
                text="Как меня зовут?",
                predicate="name",
            ),
        )

        self.assertEqual(
            len(prepared.selected_memory_ids),
            1,
        )

        self.engine.mark_used(
            prepared.selected_memory_ids,
            self.access,
        )

        for record in self.records():
            expected = int(record.id in prepared.selected_memory_ids)

            self.assertEqual(
                record.access_count,
                expected,
            )

    def test_correction_in_context(self):

        self.remember("Меня зовут Семён")

        self.access.message_id = "message-2"

        result = self.engine.correct(
            "Меня зовут Александр",
            self.access,
            self.scope,
        )

        self.assertEqual(result.saved_count, 1)

        prepared = self.prepare("Как меня зовут?")

        prompt = self.prompt(prepared)

        self.assertIn("Александр", prompt)

        self.assertNotIn("Семён", prompt)

        active = [
            record for record in self.records() if record.status == MemoryStatus.ACTIVE
        ]

        self.assertEqual(len(active), 1)

        self.assertEqual(
            prepared.selected_memory_ids,
            (active[0].id,),
        )

    def test_historical_recall(self):

        self.remember("Меня зовут Семён")

        previous = self.records()[0]

        self.access.message_id = "message-2"

        result = self.engine.correct(
            "Меня зовут Александр",
            self.access,
            self.scope,
        )

        self.assertEqual(result.saved_count, 1)

        result = self.engine.recall(
            MemoryQuery(
                text="Как меня зовут?",
                predicate="name",
                as_of=previous.valid_from,
                include_historical=True,
            ),
            self.access,
        )

        self.assertEqual(len(result.hits), 1)

        self.assertEqual(
            result.hits[0].record.id,
            previous.id,
        )

    def test_forget_removes_context(self):

        self.remember("Меня зовут Семён")

        record = self.records()[0]

        result = self.engine.forget(
            record.logical_id,
            self.access,
        )

        self.assertTrue(result.success)

        prepared = self.prepare("Как меня зовут?")

        self.assertNotIn(
            "Семён",
            self.prompt(prepared),
        )

        self.assertEqual(
            prepared.selected_memory_ids,
            (),
        )

    def test_disabled_memory(self):

        self.remember("Меня зовут Семён")

        self.access.memory_enabled = False

        prepared = self.prepare("Как меня зовут?")

        self.assertNotIn(
            "Семён",
            self.prompt(prepared),
        )

        self.assertEqual(
            prepared.selected_memory_ids,
            (),
        )

    def test_temporary_chat(self):

        self.remember("Меня зовут Семён")

        self.access.is_saved_chat = False

        prepared = self.prepare("Как меня зовут?")

        self.assertEqual(
            prepared.selected_memory_ids,
            (),
        )

        self.assertNotIn(
            "Семён",
            self.prompt(prepared),
        )

    def test_user_isolation(self):

        self.remember("Меня зовут Семён")

        other_scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-2",
        )

        other_access = MemoryAccessContext(
            user_id="user-2",
            chat_id="chat-2",
            message_id="message-2",
            allowed_scopes=[other_scope],
            writable_scopes=[other_scope],
        )

        prepared = self.prepare(
            "Как меня зовут?",
            access=other_access,
        )

        self.assertEqual(
            prepared.selected_memory_ids,
            (),
        )

        self.assertNotIn(
            "Семён",
            self.prompt(prepared),
        )

    def test_dense_failure_fallback(self):

        self.engine = create_memory_engine(
            repository=self.repository,
            vector_store=FailingVectorStore(
                dimension=3,
            ),
            embeddings=FakeEmbeddings(),
        )

        self.remember("Меня зовут Семён")

        result = self.engine.recall(
            MemoryQuery(text="Как меня зовут?"),
            self.access,
        )

        self.assertTrue(result.diagnostics.degraded)

        self.assertGreater(
            len(result.hits),
            0,
        )

        prepared = self.prepare("Как меня зовут?")

        self.assertIn(
            "Семён",
            self.prompt(prepared),
        )

    def test_empty_memory_context(self):

        prepared = self.prepare("Как меня зовут?")

        self.assertEqual(
            prepared.selected_memory_ids,
            (),
        )

        self.assertIn(
            "Как меня зовут?",
            self.prompt(prepared),
        )

    def test_memory_token_budget(self):

        self.remember("Меня зовут Семён")

        self.access.message_id = "message-2"

        self.remember("Мне 19 лет")

        query = "Как меня зовут и сколько мне лет?"

        memory_result = self.engine.recall(
            MemoryQuery(text=query),
            self.access,
        )

        self.assertEqual(len(memory_result.hits), 2)

        turn = parse_messages(
            [
                Message(role="user", content=query),
            ]
        )

        system_prompt = "Ты полезный ассистент."

        # Сначала определяем минимальный бюджет
        # без добавления воспоминаний.

        baseline = self.pipeline.prepare(
            query=query,
            turn=turn,
            rag_result=None,
            system_prompt=system_prompt,
            memory_result=None,
            include_legacy_profile=False,
        )

        baseline_tokens = self.pipeline.counter.count_messages(
            baseline.assembly.messages
        )

        # Оставляем место только для обязательного контекста.

        config = TokenBudgetConfig(
            context_window=baseline_tokens + 128,
            output_reserve=128,
            safety_margin=0,
        )

        limited_pipeline = ContextPipeline(
            counter=self.pipeline.counter,
            config=config,
        )

        prepared = limited_pipeline.prepare(
            query=query,
            turn=turn,
            rag_result=None,
            system_prompt=system_prompt,
            memory_result=memory_result,
            include_legacy_profile=False,
        )

        actual_tokens = self.pipeline.counter.count_messages(prepared.assembly.messages)

        self.assertLessEqual(
            actual_tokens,
            config.input_budget,
        )

        self.assertEqual(
            prepared.selected_memory_ids,
            (),
        )

        self.assertIn(
            query,
            self.prompt(prepared),
        )

    def test_rag_memory_history_integration(self):

        self.remember("Меня зовут Семён")

        query = "Как меня зовут и что такое BM25?"

        memory_result = self.engine.recall(
            MemoryQuery(text=query),
            self.access,
        )

        rag_text = "BM25 — алгоритм ранжирования документов."

        source = SourceReference(
            chunk_id="chunk-1",
            document_id="doc-1",
            filename="search.txt",
            file_type="txt",
            start=0,
            end=len(rag_text),
            start_line=1,
            end_line=1,
            fragment_start=0,
            fragment_end=len(rag_text),
        )

        match = ContextMatch(
            chunk_id="chunk-1",
            rank=1,
            original_rank=1,
            retrieval_score=0.95,
            reranker_score=0.98,
            input_index=1,
        )

        fragment = ContextFragment(
            text=rag_text,
            document_id="doc-1",
            filename="search.txt",
            file_type="txt",
            start=0,
            end=len(rag_text),
            sources=(source,),
            matches=(match,),
        )

        rag_result = ContextResult(
            text=rag_text,
            fragments=(fragment,),
            references={"S1": (source,)},
            token_count=self.pipeline.counter.count_text(rag_text),
            token_budget=1000,
            input_count=1,
            invalid_count=0,
            budget_skipped=0,
            near_duplicate_skipped=0,
            overlap_merges=0,
            exact_duplicates_removed=0,
        )

        turn = parse_messages(
            [
                Message(
                    role="user",
                    content="Расскажи о поисковых алгоритмах.",
                ),
                Message(
                    role="assistant",
                    content="Начнём с информационного поиска.",
                ),
                Message(
                    role="user",
                    content=query,
                ),
            ]
        )

        prepared = self.pipeline.prepare(
            query=query,
            turn=turn,
            rag_result=rag_result,
            system_prompt="Ты полезный ассистент.",
            memory_result=memory_result,
            include_legacy_profile=False,
        )

        prompt = self.prompt(prepared)

        # Memory
        self.assertIn("Семён", prompt)

        # RAG
        self.assertIn(rag_text, prompt)

        # History
        self.assertIn(
            "Начнём с информационного поиска.",
            prompt,
        )

        # Current query
        self.assertIn(query, prompt)

        # Memory IDs
        self.assertEqual(
            len(prepared.selected_memory_ids),
            1,
        )

        # RAG references
        self.assertIn("S1", prepared.references)

        self.assertEqual(
            prepared.references["S1"],
            (source,),
        )

    def test_legacy_profile_disabled(self):

        self.remember("Меня зовут Семён")

        query = "Как меня зовут?"

        memory_result = self.engine.recall(
            MemoryQuery(text=query),
            self.access,
        )

        turn = parse_messages(
            [
                Message(
                    role="user",
                    content=query,
                ),
            ]
        )

        legacy_marker = "LEGACY_PROFILE_TEST_MARKER"

        turn.memory.append(legacy_marker)

        legacy_enabled = self.pipeline.prepare(
            query=query,
            turn=turn,
            rag_result=None,
            system_prompt="Ты полезный ассистент.",
            memory_result=memory_result,
            include_legacy_profile=True,
        )

        legacy_disabled = self.pipeline.prepare(
            query=query,
            turn=turn,
            rag_result=None,
            system_prompt="Ты полезный ассистент.",
            memory_result=memory_result,
            include_legacy_profile=False,
        )

        self.assertIn(
            legacy_marker,
            self.prompt(legacy_enabled),
        )

        self.assertNotIn(
            legacy_marker,
            self.prompt(legacy_disabled),
        )

        self.assertIn(
            "Семён",
            self.prompt(legacy_disabled),
        )

        self.assertEqual(
            len(legacy_disabled.selected_memory_ids),
            1,
        )

        # Исходный объект не должен изменяться.

        self.assertEqual(
            turn.memory,
            [legacy_marker],
        )


if __name__ == "__main__":
    unittest.main()
