import unittest

from gpthub.memory.enums import (
    MemoryScope,
    MemoryMode,
)

from gpthub.memory.models import (
    MemoryAccessContext,
    ScopeRef,
)

from gpthub.memory.policy import MemoryPolicy
from gpthub.memory.router import MemoryRouter

from gpthub.memory.extraction import (
    ExtractionRequest,
    LLMExtractor,
    HybridExtractor,
)


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def generate_json(
        self,
        *,
        system_prompt,
        user_prompt,
        schema,
    ):
        self.calls += 1

        if isinstance(self.response, Exception):
            raise self.response

        return self.response


class TestHybridExtraction(unittest.TestCase):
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

        self.policy = MemoryPolicy()
        self.router = MemoryRouter()

    def fact(self, **kwargs):

        fact = {
            "memory_type": "semantic",
            "category": "project",
            "content": "Пользователь работает над GPTHUB",
            "subject": "user",
            "predicate": "project",
            "cardinality": "multiple",
            "value": "GPTHUB",
            "evidence": "Мы разрабатываем GPTHUB",
            "confidence": 0.95,
            "importance": 0.9,
            "stability": 0.8,
        }

        fact.update(kwargs)

        return fact

    def run_pipeline(
        self,
        text,
        response,
    ):

        route = self.router.route(text)

        decision = self.policy.evaluate(
            route,
            self.access,
            self.scope,
        )

        request = ExtractionRequest(
            text=route.payload,
            access=self.access,
            scope=self.scope,
            mode=decision.extraction_mode,
        )

        llm = FakeLLM(response)

        extractor = HybridExtractor(llm_extractor=LLMExtractor(llm))

        result = extractor.extract(
            request,
            decision,
        )

        return result, llm

    def test_rules_only(self):

        result, llm = self.run_pipeline(
            "Меня зовут Семён",
            {"facts": []},
        )

        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(llm.calls, 0)

    def test_llm_fallback(self):

        result, llm = self.run_pipeline(
            "Мы разрабатываем GPTHUB",
            {"facts": [self.fact()]},
        )

        self.assertEqual(llm.calls, 1)
        self.assertEqual(len(result.candidates), 1)

    def test_trivial_message(self):

        result, llm = self.run_pipeline(
            "Спасибо!",
            {"facts": []},
        )

        self.assertEqual(llm.calls, 0)
        self.assertEqual(result.candidates, [])

    def test_fabricated_evidence(self):

        result, _ = self.run_pipeline(
            "Мы разрабатываем GPTHUB",
            {"facts": [self.fact(evidence="Несуществующая цитата")]},
        )

        self.assertEqual(result.candidates, [])
        self.assertEqual(result.rejected, 1)

    def test_llm_failure(self):

        result, _ = self.run_pipeline(
            "Меня зовут Семён. Мы разрабатываем GPTHUB.",
            RuntimeError("Unavailable"),
        )

        self.assertTrue(result.degraded)
        self.assertEqual(len(result.candidates), 1)

    def test_invalid_json(self):

        result, _ = self.run_pipeline(
            "Мы разрабатываем GPTHUB",
            "invalid json",
        )

        self.assertTrue(result.degraded)
        self.assertEqual(result.candidates, [])

    def test_duplicate_merge(self):

        result, _ = self.run_pipeline(
            "Меня зовут Семён. Мы разрабатываем GPTHUB.",
            {
                "facts": [
                    self.fact(
                        category="identity",
                        content="Имя пользователя Семён",
                        predicate="name",
                        cardinality="single",
                        value="Семён",
                        evidence="Меня зовут Семён",
                    )
                ]
            },
        )

        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.duplicates, 1)

    def test_review_mode(self):

        self.access.mode = MemoryMode.REVIEW

        result, _ = self.run_pipeline(
            "Мы разрабатываем GPTHUB",
            {"facts": [self.fact()]},
        )

        self.assertTrue(result.candidates[0].requires_review)

    def test_secret_blocked(self):

        result, llm = self.run_pipeline(
            "password: test_secret",
            {"facts": []},
        )

        self.assertEqual(llm.calls, 0)
        self.assertEqual(result.candidates, [])

    def test_prospective_memory(self):

        result, _ = self.run_pipeline(
            "Планирую закончить память завтра",
            {
                "facts": [
                    self.fact(
                        memory_type="prospective",
                        category="goal",
                        subject=None,
                        predicate=None,
                        value=None,
                        content=("Пользователь планирует закончить память завтра"),
                        evidence=("Планирую закончить память завтра"),
                    )
                ]
            },
        )

        self.assertEqual(len(result.candidates), 1)

        self.assertEqual(
            result.candidates[0].memory.candidate.memory_type.value,
            "prospective",
        )

    def test_suppression(self):

        result, llm = self.run_pipeline(
            "Не запоминай это",
            {"facts": []},
        )

        self.assertEqual(llm.calls, 0)
        self.assertEqual(result.candidates, [])


if __name__ == "__main__":
    unittest.main()
