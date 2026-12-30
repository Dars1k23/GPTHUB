import unittest

from gpthub.chat.messages import Message, text_messages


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
