import unittest

from gpthub.memory.enums import MemoryIntent
from gpthub.memory.router import MemoryRouter


class TestMemoryRouter(unittest.TestCase):
    def setUp(self):
        self.router = MemoryRouter()

    def test_intents(self):
        cases = (
            (
                "Запомни, что я использую Python",
                MemoryIntent.REMEMBER,
            ),
            (
                "Забудь мой адрес",
                MemoryIntent.FORGET,
            ),
            (
                "Исправь в памяти моё имя",
                MemoryIntent.CORRECT,
            ),
            (
                "Что ты обо мне помнишь?",
                MemoryIntent.INSPECT,
            ),
            (
                "Помнишь наш проект?",
                MemoryIntent.RECALL,
            ),
            (
                "Не запоминай это",
                MemoryIntent.SUPPRESS,
            ),
            (
                "Как работает BM25?",
                MemoryIntent.GENERAL,
            ),
            (
                "Remember that I use Python",
                MemoryIntent.REMEMBER,
            ),
            (
                "Forget my old address",
                MemoryIntent.FORGET,
            ),
            (
                "Don't remember this",
                MemoryIntent.SUPPRESS,
            ),
            (
                "What do you remember about me?",
                MemoryIntent.INSPECT,
            ),
        )

        for text, expected in cases:
            with self.subTest(text=text):
                result = self.router.route(text)

                self.assertEqual(
                    result.intent,
                    expected,
                )

    def test_payload_ru(self):
        result = self.router.route("Запомни, что я использую Python")

        self.assertEqual(
            result.payload,
            "я использую Python",
        )

    def test_payload_en(self):
        result = self.router.route("Remember that I use Python")

        self.assertEqual(
            result.payload,
            "I use Python",
        )

    def test_quoted_command(self):
        result = self.router.route('Переведи фразу "Запомни моё имя"')

        self.assertEqual(
            result.intent,
            MemoryIntent.GENERAL,
        )

    def test_command_inside_text(self):
        result = self.router.route("Он сказал мне запомни этот пароль")

        self.assertEqual(
            result.intent,
            MemoryIntent.GENERAL,
        )

    def test_polite_command(self):
        result = self.router.route("Пожалуйста, запомни моё имя")

        self.assertEqual(
            result.intent,
            MemoryIntent.REMEMBER,
        )

    def test_empty_message(self):
        result = self.router.route("  ")

        self.assertEqual(
            result.intent,
            MemoryIntent.GENERAL,
        )

        self.assertEqual(result.payload, "")


if __name__ == "__main__":
    unittest.main()
