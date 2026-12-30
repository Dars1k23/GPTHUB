import unittest

from src.chat_messages import Message, text_messages


class ChatMessageTests(unittest.TestCase):
    def test_native_tool_context_after_user(self):
        question, history = text_messages([
            Message(role="user", content="Как меня зовут?"),
            Message(role="assistant", content=None, tool_calls=[
                {"id": "test", "function": {"name": "recall_memories"}},
            ]),
            Message(role="tool", tool_call_id="test", content="Имя: Илья"),
        ])
        self.assertEqual(question, "Как меня зовут?")
        self.assertEqual(len(history), 1)
        self.assertIn("Имя: Илья", history[0]["content"])

    def test_history_and_null_messages(self):
        question, history = text_messages([
            Message(role="user", content="Привет"),
            Message(role="assistant", content=None),
            Message(role="assistant", content="Привет!"),
            Message(role="user", content=[{"type": "text", "text": "Как дела?"}]),
        ])
        self.assertEqual(question, "Как дела?")
        self.assertEqual(history, [
            {"role": "user", "content": "Привет"},
            {"role": "assistant", "content": "Привет!"},
        ])

    def test_empty_user_for_attachments(self):
        self.assertEqual(text_messages([Message(role="user", content=None)]), ("", []))

    def test_completed_web_turn_keeps_answer_without_reinjecting_pages(self):
        messages = [
            Message(role="user", content="Найди данные"),
            Message(role="assistant", tool_calls=[
                {"id": "page", "function": {"name": "fetch_url"}},
                {"id": "search", "function": {"name": "search_web"}},
            ]),
            Message(role="tool", tool_call_id="page", content="Полный текст " * 5000),
            Message(role="tool", tool_call_id="search", content="Результаты поиска"),
            Message(role="assistant", content="Значение равно 42."),
            Message(role="user", content="Покажи график"),
        ]
        for tool_history in (None, []):
            query, history = text_messages(messages, tool_history=tool_history)
            self.assertEqual(query, "Покажи график")
            self.assertEqual(history, [
                {"role": "user", "content": "Найди данные"},
                {"role": "assistant", "content": "Значение равно 42."},
            ])
