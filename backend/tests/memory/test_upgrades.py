"""Regression cases from the GPTHUB 3 review. No network or model required."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from unittest.mock import patch
from uuid import uuid4

from gpthub.chat.context_pipeline import ContextPipeline
from gpthub.chat.messages import Message, parse_messages
from gpthub.chat.token_budget import TokenCounter
from gpthub.memory import (
    MemoryAccessContext,
    MemoryConfig,
    MemoryQuery,
    ScopeRef,
    create_memory_engine,
)
from gpthub.memory.models import MemoryRecord, utc_now
from gpthub.memory.storage import InMemoryVectorStore
from tests.chat.test_context_assembler import MockTokenizer


class Embeddings:
    def embed(self, text):
        return [1.0, 0.0]


class CountingModel:
    def __init__(self):
        self.calls = 0

    def generate_json(self, **kwargs):
        self.calls += 1
        return {"relation": "unrelated"}


class Upgrades(unittest.TestCase):
    def setUp(self):
        self.scope = ScopeRef(scope_type="user", scope_id="u")
        self.access = MemoryAccessContext(
            user_id="u",
            chat_id="c",
            message_id="1",
            allowed_scopes=[self.scope],
            writable_scopes=[self.scope],
            mode="automatic",
        )
        self.e = create_memory_engine()

    def save(self, text, mid="1"):
        return self.e.remember(
            text, self.access.model_copy(update={"message_id": mid}), self.scope
        )

    def test_write_matrix(self):
        cases = [
            ("Запомни, что меня зовут Семён.", {"name": "Семён"}),
            ("Запомни, мне 19 лет.", {"age": 19}),
            ("Я программирую на Python.", {"programming_language": "Python"}),
            ("Запомни, я интересуюсь ML.", {"interest": "ML"}),
            (
                "Запомни, что меня зовут Семён и мне 19 лет.",
                {"name": "Семён", "age": 19},
            ),
            (
                "Запомни, я предпочитаю короткие ответы.",
                {"preference": "короткие ответы"},
            ),
            (
                "Запомни, в GPTHUB окно контекста 16384 токена.",
                {"context_window": 16384},
            ),
            (
                "Запомни, в GPTHUB векторная база — Qdrant.",
                {"vector_database": "Qdrant"},
            ),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                e = create_memory_engine()
                o = e.observe(text, self.access, self.scope)
                self.assertEqual(o.saved_count, len(expected))
                self.assertEqual(
                    {r.key.predicate: r.value for r in e.inspect(self.access).records},
                    expected,
                )

    def test_negative_matrix(self):
        model = CountingModel()
        e = create_memory_engine(llm=model)
        for text in [
            "Мне 19 лет?",
            "Меня зовут Ваня?",
            "Мне 19 лет. Не запоминай это.",
            "Не запоминай, что мне 19 лет.",
            "Переведи на английский. Меня зовут Иван.",
            "Кстати, не запоминай. Меня зовут Иван.",
            "Я интересуюсь ML, но это не запоминай.",
            "Представь, что мне 19 лет.",
            "Запомни, мне 19 лет, но не сохраняй это",
            "I'm 30. Don't save this.",
            "Запомни: пароль=abc",
        ]:
            with self.subTest(text=text):
                self.assertEqual(
                    e.observe(text, self.access, self.scope).extracted_candidates, 0
                )
        self.assertEqual(model.calls, 0)
        self.assertEqual(e.inspect(self.access).total, 0)

    def test_recall_matrix(self):
        for i, text in enumerate(
            [
                "Меня зовут Семён",
                "Мне 19 лет",
                "Я программирую на Python",
                "Я интересуюсь ML",
            ]
        ):
            self.save(text, str(i))
        for q, pred in [
            ("Как меня зовут?", "name"),
            ("Сколько мне лет?", "age"),
            ("Чем я интересуюсь?", "interest"),
            ("На чём я программирую?", "programming_language"),
            ("А как моё имя?", "name"),
            ("Какой у меня возраст?", "age"),
            ("Что мне интересно?", "interest"),
            ("На каком языке я пишу код?", "programming_language"),
        ]:
            with self.subTest(question=q):
                self.assertEqual(
                    self.e.ask(q, self.access).hits[0].record.key.predicate, pred
                )

    def test_languages_are_independent(self):
        self.save("Я программирую на Python и C++")
        self.assertEqual(
            {r.value for r in self.e.inspect(self.access).records}, {"Python", "C++"}
        )

    def test_replay_after_change_and_delete(self):
        first = self.save("Меня зовут Иван").writes.results[0]
        self.save("Меня зовут Пётр", "2")
        self.assertEqual(self.save("Меня зовут Иван").ignored_count, 1)
        self.assertEqual(
            self.e.ask("Как меня зовут?", self.access).hits[0].record.value, "Пётр"
        )
        self.assertTrue(self.e.forget(first.logical_id, self.access).success)
        self.assertEqual(self.save("Меня зовут Иван").saved_count, 0)
        self.assertEqual(self.e.inspect(self.access).total, 0)
        self.assertEqual(self.save("Меня зовут Иван", "3").saved_count, 1)

    def test_revision_and_rollback(self):
        add = self.e.repository.add

        def fail_second(record):
            if record.key.predicate == "age":
                raise RuntimeError("unavailable")
            return add(record)

        text = "Меня зовут Иван и мне 25 лет"
        with patch.object(self.e.repository, "add", side_effect=fail_second):
            self.assertEqual(self.save(text).failed_count, 2)
        self.assertEqual(self.e.inspect(self.access).total, 0)
        self.assertEqual(self.save(text).saved_count, 2)
        self.access.message_revision = 1
        self.assertEqual(self.save("Мне 26 лет").saved_count, 1)
        self.access.message_revision = 0
        self.assertEqual(self.save(text).saved_count, 0)

    def test_parallel_retries(self):
        with ThreadPoolExecutor(4) as pool:
            outcomes = list(pool.map(self.save, ["Меня зовут Иван"] * 8))
        self.assertEqual(sum(r.saved_count for r in outcomes), 1)
        self.assertEqual(self.e.inspect(self.access).total, 1)

    def test_separate_chat_and_person(self):
        self.save("Мне 19 лет")
        self.e.ask("Сколько мне лет?", self.access)
        for updates in (
            {"user_id": "v"},
            {"chat_id": "other"},
            {"allowed_scopes": []},
            {"is_saved_chat": False},
        ):
            other = self.access.model_copy(update=updates)
            self.assertEqual(self.e.ask("А сейчас?", other).hits, [])
        forged = self.access.model_copy(update={"user_id": "v"})
        self.assertEqual(self.e.inspect(forged).total, 0)
        self.assertFalse(
            self.e.forget(
                self.e.inspect(self.access).records[0].logical_id, forged
            ).success
        )

    def test_project_and_followups(self):
        p = ScopeRef(scope_type="project", scope_id="gpthub")
        self.scope = p
        self.access.allowed_scopes = [p]
        self.access.writable_scopes = [p]
        self.assertEqual(self.save("Меня зовут Иван").saved_count, 0)
        self.assertEqual(self.save("В другой окно контекста 8192").saved_count, 0)
        self.save("Для GPTHUB используем окно 8192")
        self.save(
            "Саня поднял контекстное окно с 8192 до 16384, потому что обрезалась история",
            "2",
        )
        self.assertEqual(
            self.e.ask("Какое у нас окно?", self.access).hits[0].record.value, 16384
        )
        self.assertEqual(
            self.e.ask("А что было до этого?", self.access).hits[0].record.value, 8192
        )
        record = self.e.ask("Почему поменяли?", self.access).hits[0].record
        self.assertEqual(record.metadata["actor"], "Саня")
        self.assertEqual(record.metadata["reason"], "обрезалась история")
        self.e.working.clock = lambda: float("inf")
        self.assertFalse(self.e.ask("А сейчас?", self.access).hits)

    def test_rejected_unrelated_evidence(self):
        model = CountingModel()
        model.generate_json = lambda **kw: dict(
            facts=[
                dict(
                    memory_type="semantic",
                    category="identity",
                    content="Пользователю 74 года",
                    subject="user",
                    predicate="age",
                    value=74,
                    evidence="учусь",
                    confidence=0.99,
                    importance=0.9,
                    stability=0.9,
                )
            ]
        )
        self.e = create_memory_engine(llm=model)
        self.assertIn("unsupported_value", self.save("Я учусь в университете").warnings)
        self.assertEqual(self.e.inspect(self.access).total, 0)

    def test_expired_range(self):
        now = utc_now()
        self.e.repository.add(
            MemoryRecord(
                owner_id="u",
                scope=self.scope,
                memory_type="episodic",
                category="episode",
                content="Поездка",
                content_hash="x",
                status="expired",
                valid_from=now - timedelta(days=15),
                expires_at=now - timedelta(days=10),
                confidence=1,
            )
        )
        for days, expected in [(3, 0), (10, 0), (12, 1)]:
            q = MemoryQuery(
                time_from=now - timedelta(days=days), include_historical=True
            )
            self.assertEqual(len(self.e.recall(q, self.access).hits), expected)

    def test_filter_and_exact_value(self):
        self.save("Меня зовут Иван")
        for args in [
            dict(categories=["identity"]),
            dict(subject="user"),
            dict(memory_types=["semantic"]),
            dict(text="Иван"),
        ]:
            self.assertEqual(
                len(self.e.recall(MemoryQuery(**args), self.access).hits), 1
            )

    def test_review_and_vector_lifecycle(self):
        vectors = InMemoryVectorStore(2)
        self.e = create_memory_engine(vector_store=vectors, embeddings=Embeddings())
        self.access.mode = "review"

        def propose(text, mid):
            self.access.message_id = mid
            return self.e.observe(text, self.access, self.scope).writes.results[0]

        first = propose("Меня зовут Иван", "1")
        old = self.e.confirm(first.record_id, self.access)
        self.assertEqual(vectors.count(scopes=[self.scope]), 1)
        pending = propose("Меня зовут Пётр", "2")
        self.assertIsNone(self.e.confirm(pending.record_id, self.access))
        self.assertIsNone(
            self.e.accept_replacement(pending.record_id, uuid4(), self.access)
        )
        current = self.e.accept_replacement(pending.record_id, old.id, self.access)
        self.assertEqual(current.version, 2)
        self.assertEqual(current.logical_id, old.logical_id)
        self.assertEqual(vectors.search([1, 0], scopes=[self.scope])[0][0], current.id)
        self.assertEqual(vectors.count(scopes=[self.scope]), 1)
        self.assertEqual(self.e.inspect(self.access).total, 2)

    def test_pending_removed_with_target(self):
        old = self.save("Меня зовут Иван").writes.results[0]
        self.access.mode = "review"
        self.access.message_id = "2"
        proposal = self.e.observe(
            "Меня зовут Пётр", self.access, self.scope
        ).writes.results[0]
        self.e.forget(old.logical_id, self.access)
        self.assertIsNone(self.e.confirm(proposal.record_id, self.access))
        self.assertEqual(self.e.inspect(self.access).total, 0)

    def test_vector_retry_and_expiration(self):
        store = InMemoryVectorStore(2)
        self.e = create_memory_engine(vector_store=store, embeddings=Embeddings())
        with patch.object(store, "upsert", side_effect=RuntimeError):
            self.assertTrue(self.save("Мне 19 лет").degraded)
        self.assertEqual(self.e.retry_vectors(self.access), [])
        self.assertEqual(store.count(scopes=[self.scope]), 1)
        self.e.maintenance.maintain(self.access, utc_now() + timedelta(days=400))
        self.assertEqual(store.count(scopes=[self.scope]), 0)

    def test_comparison_limit(self):
        model = CountingModel()
        self.e = create_memory_engine(
            config=MemoryConfig(max_semantic_comparisons=2),
            llm=model,
            embeddings=Embeddings(),
            vector_store=InMemoryVectorStore(2),
        )
        for i in range(7):
            self.save(f"Я интересуюсь темой {i}", str(i))
        self.assertEqual(model.calls, 11)

    def test_legacy_tool_and_history(self):
        self.save("Меня зовут Иван")
        self.save("Меня зовут Пётр", "2")
        memory = self.e.recall(
            MemoryQuery(text="Как меня зовут?", include_historical=True), self.access
        )
        turn = parse_messages(
            [
                Message(role="user", content="Q"),
                Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        dict(
                            id="r", function=dict(name="recall_memories", arguments={})
                        )
                    ],
                ),
                Message(role="tool", tool_call_id="r", content="OLD_PROFILE"),
            ]
        )
        ctx = ContextPipeline(counter=TokenCounter(MockTokenizer())).prepare(
            query="Q",
            turn=turn,
            rag_result=None,
            system_prompt="S",
            memory_result=memory,
            include_legacy_profile=False,
        )
        text = ctx.assembly.messages[-1]["content"]
        self.assertNotIn("OLD_PROFILE", text)
        self.assertIn("superseded", text)
        self.assertIn("valid_until", text)
        self.assertIn("active", text)

    def test_plans_decisions_and_procedures(self):
        for i, (text, q, kind) in enumerate(
            [
                ("Планирую закончить память завтра", "Какие мои планы?", "prospective"),
                ("Мы решили использовать PostgreSQL", "Что мы решили?", "episodic"),
                (
                    "Процедура: сначала проверить тесты",
                    "Какой порядок действий?",
                    "procedural",
                ),
            ]
        ):
            self.assertEqual(self.save(text, str(i)).saved_count, 1)
            self.assertEqual(
                self.e.ask(q, self.access).hits[0].record.memory_type.value, kind
            )

    def test_distinct_named_projects(self):
        self.save("В Alpha окно контекста 8192")
        self.save("В Beta окно контекста 16384", "2")
        self.assertEqual(
            self.e.ask("Какое окно контекста в Alpha?", self.access)
            .hits[0]
            .record.value,
            8192,
        )
        self.assertFalse(self.e.ask("Какое окно контекста в Gamma?", self.access).hits)
        self.assertFalse(self.e.ask("Какое окно контекста?", self.access).hits)

    def test_defaults_are_effective(self):
        self.e = create_memory_engine(
            config=MemoryConfig(default_mode="off", retrieval_top_k=1)
        )
        self.save("Я интересуюсь ML")
        self.save("Я интересуюсь NLP", "2")
        self.assertEqual(
            len(self.e.recall(MemoryQuery(text="Мои интересы"), self.access).hits), 1
        )
        anonymous = MemoryAccessContext(
            user_id="u", allowed_scopes=[self.scope], writable_scopes=[self.scope]
        )
        self.assertFalse(self.e.inspect(anonymous).authorized)
        self.assertFalse(
            self.e.remember("Мне 25 лет", anonymous, self.scope).saved_count
        )

    def test_unavailable_vector_delete_retried(self):
        store = InMemoryVectorStore(2)
        self.e = create_memory_engine(vector_store=store, embeddings=Embeddings())
        logical = self.save("Меня зовут Сергей").writes.results[0].logical_id
        with patch.object(store, "delete", side_effect=RuntimeError):
            self.assertTrue(self.e.forget(logical, self.access).cleanup_required)
        self.assertFalse(self.e.ask("Как меня зовут?", self.access).hits)
        self.e.retry_vectors(self.access)
        self.assertEqual(store.count(scopes=[self.scope]), 0)
