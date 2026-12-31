import unittest

from gpthub.memory.enums import (
    MemoryScope,
    MemoryMode,
    ExtractionMode,
)

from gpthub.memory.models import (
    MemoryAccessContext,
    ScopeRef,
)

from gpthub.memory.extraction.protocols import (
    ExtractionRequest,
)

from gpthub.memory.extraction.guard import (
    ExtractionGuard,
)

from gpthub.memory.extraction.rules import (
    RuleBasedExtractor,
)

from gpthub.memory.extraction.validator import (
    EvidenceValidator,
)


class TestExtraction(unittest.TestCase):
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
            mode=MemoryMode.CONSERVATIVE,
        )

        self.extractor = RuleBasedExtractor()
        self.guard = ExtractionGuard()
        self.validator = EvidenceValidator()

    def request(self, text):
        return ExtractionRequest(
            text=text,
            access=self.access,
            scope=self.scope,
            mode=ExtractionMode.CONSERVATIVE,
        )

    def extract(self, text):
        return self.extractor.extract(self.request(text)).candidates

    def test_name(self):
        result = self.extract("Меня зовут Семён")

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].value, "Семён")
        self.assertEqual(
            result[0].key.predicate,
            "name",
        )

    def test_age(self):
        result = self.extract("Мне 19 лет")

        self.assertEqual(result[0].value, 19)

    def test_invalid_age(self):
        self.assertEqual(
            self.extract("Мне 999 лет"),
            [],
        )

    def test_english(self):
        result = self.extract("My name is Alex")

        self.assertEqual(result[0].value, "Alex")

    def test_multiple_facts(self):
        result = self.extract("Меня зовут Семён. Мне 19 лет. Я программирую на Python.")

        self.assertEqual(len(result), 3)

    def test_hypothetical(self):
        request = self.request("Представь, что меня зовут Александр")

        self.assertFalse(self.guard.evaluate(request).allowed)

    def test_translation(self):
        request = self.request("Переведи: меня зовут Семён")

        self.assertFalse(self.guard.evaluate(request).allowed)

    def test_secret(self):
        request = self.request("password: test_secret")

        self.assertFalse(self.guard.evaluate(request).allowed)

    def test_quoted_content(self):
        request = self.request("«Меня зовут Александр»")

        self.assertFalse(self.guard.evaluate(request).allowed)

    def test_third_party(self):
        result = self.extract("Он сказал, что меня зовут Александр")

        self.assertEqual(result, [])

    def test_valid_evidence(self):
        request = self.request("Меня зовут Семён")

        candidate = self.extractor.extract(request).candidates[0]

        self.assertTrue(
            self.validator.validate(
                candidate,
                request,
            ).valid
        )

    def test_fabricated_evidence(self):
        request = self.request("Меня зовут Семён")

        candidate = self.extractor.extract(request).candidates[0]

        candidate.source.evidence = "Меня зовут Александр"

        self.assertFalse(
            self.validator.validate(
                candidate,
                request,
            ).valid
        )

    def test_wrong_digest(self):
        request = self.request("Меня зовут Семён")

        candidate = self.extractor.extract(request).candidates[0]

        candidate.source.source_digest = "fake"

        self.assertFalse(
            self.validator.validate(
                candidate,
                request,
            ).valid
        )


if __name__ == "__main__":
    unittest.main()
