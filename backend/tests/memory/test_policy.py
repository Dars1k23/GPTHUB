import unittest

from gpthub.memory.enums import (
    MemoryMode,
    MemoryScope,
    MemoryType,
    MemorySourceType,
    ExtractionMethod,
    ExtractionMode,
)

from gpthub.memory.models import (
    ScopeRef,
    MemoryAccessContext,
    MemoryCandidate,
    MemorySource,
    MemoryKey,
)

from gpthub.memory.router import MemoryRouter
from gpthub.memory.policy import MemoryPolicy


class TestMemoryPolicy(unittest.TestCase):
    def setUp(self):
        self.policy = MemoryPolicy()
        self.router = MemoryRouter()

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
            mode=MemoryMode.CONSERVATIVE,
        )

    def evaluate(self, text):
        return self.policy.evaluate(
            self.router.route(text),
            self.access,
            self.scope,
        )

    def candidate(
        self,
        confidence=0.95,
        stability=0.9,
        source_type=MemorySourceType.USER_MESSAGE,
    ):
        return MemoryCandidate(
            scope=self.scope,
            memory_type=MemoryType.SEMANTIC,
            category="identity",
            content="Имя пользователя — Семён",
            key=MemoryKey(
                subject="user",
                predicate="name",
            ),
            value="Семён",
            confidence=confidence,
            stability=stability,
            source=MemorySource(
                source_type=source_type,
                extraction_method=(ExtractionMethod.RULE_BASED),
                actor_id="user-1",
                chat_id="chat-1",
                message_id="message-1",
                evidence="Меня зовут Семён",
            ),
        )

    def test_modes(self):
        cases = (
            (
                MemoryMode.OFF,
                ExtractionMode.NONE,
                False,
            ),
            (
                MemoryMode.EXPLICIT,
                ExtractionMode.NONE,
                True,
            ),
            (
                MemoryMode.CONSERVATIVE,
                ExtractionMode.CONSERVATIVE,
                True,
            ),
            (
                MemoryMode.AUTOMATIC,
                ExtractionMode.AUTOMATIC,
                True,
            ),
            (
                MemoryMode.REVIEW,
                ExtractionMode.REVIEW,
                True,
            ),
        )

        for mode, extraction, retrieval in cases:
            with self.subTest(mode=mode):
                self.access.mode = mode

                result = self.evaluate("Меня зовут Семён")

                self.assertEqual(
                    result.extraction_mode,
                    extraction,
                )

                self.assertEqual(
                    result.allow_retrieval,
                    retrieval,
                )

    def test_explicit_remember(self):
        self.access.mode = MemoryMode.EXPLICIT

        result = self.evaluate("Запомни моё имя")

        self.assertEqual(
            result.extraction_mode,
            ExtractionMode.EXPLICIT,
        )

    def test_suppression(self):
        result = self.evaluate("Не запоминай это")

        self.assertTrue(result.suppress_storage)
        self.assertFalse(result.allow_extraction)

    def test_forget_when_off(self):
        self.access.mode = MemoryMode.OFF

        result = self.evaluate("Забудь моё имя")

        self.assertTrue(result.allow_forget)

    def test_temporary_chat(self):
        self.access.is_saved_chat = False

        result = self.evaluate("Запомни моё имя")

        self.assertFalse(result.allow_extraction)
        self.assertFalse(result.allow_retrieval)

    def test_system_task(self):
        self.access.is_system_task = True

        result = self.evaluate("Запомни моё имя")

        self.assertFalse(result.allow_extraction)

    def test_read_only_scope(self):
        self.access.writable_scopes = []

        result = self.evaluate("Меня зовут Семён")

        self.assertTrue(result.allow_retrieval)
        self.assertFalse(result.allow_extraction)

    def test_inspection(self):
        result = self.evaluate("Что ты обо мне помнишь?")

        self.assertTrue(result.allow_inspection)
        self.assertFalse(result.allow_extraction)

    def test_candidate_accepted(self):
        decision = self.evaluate("Меня зовут Семён")

        result = self.policy.evaluate_candidate(
            self.candidate(),
            self.access,
            decision,
        )

        self.assertTrue(result.accepted)

    def test_low_confidence(self):
        decision = self.evaluate("Меня зовут Семён")

        result = self.policy.evaluate_candidate(
            self.candidate(confidence=0.4),
            self.access,
            decision,
        )

        self.assertFalse(result.accepted)

    def test_low_stability(self):
        decision = self.evaluate("Меня зовут Семён")

        result = self.policy.evaluate_candidate(
            self.candidate(stability=0.2),
            self.access,
            decision,
        )

        self.assertFalse(result.accepted)

    def test_review_mode(self):
        self.access.mode = MemoryMode.REVIEW

        decision = self.evaluate("Меня зовут Семён")

        result = self.policy.evaluate_candidate(
            self.candidate(),
            self.access,
            decision,
        )

        self.assertTrue(result.accepted)
        self.assertTrue(result.requires_review)

    def test_actor_mismatch(self):
        candidate = self.candidate()
        candidate.source.actor_id = "user-2"

        result = self.policy.evaluate_candidate(
            candidate,
            self.access,
            self.evaluate("Меня зовут Семён"),
        )

        self.assertFalse(result.accepted)

    def test_missing_evidence(self):
        candidate = self.candidate()
        candidate.source.evidence = None

        result = self.policy.evaluate_candidate(
            candidate,
            self.access,
            self.evaluate("Меня зовут Семён"),
        )

        self.assertFalse(result.accepted)

    def test_explicit_candidate(self):
        decision = self.evaluate("Запомни моё имя")

        result = self.policy.evaluate_candidate(
            self.candidate(
                source_type=MemorySourceType.EXPLICIT,
            ),
            self.access,
            decision,
        )

        self.assertTrue(result.accepted)


if __name__ == "__main__":
    unittest.main()
