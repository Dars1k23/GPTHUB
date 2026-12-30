"""Связь вопроса, истории, профиля и промежуточных результатов."""

import unittest
from copy import deepcopy

from gpthub.chat.messages import MEMORY_PREFIX, Message, parse_messages, text_messages
from gpthub.chat.retrieval_policy import resolve_follow_up
from gpthub.llm.ollama import OllamaGenerator


def user(text):
    return Message(role="user", content=text)


def assistant(*ids, text=None, name="lookup"):
    return Message(role="assistant", content=text, tool_calls=[
        {"id": key, "function": {"name": name}} for key in ids
    ])


def tool(key, text, name=None):
    return Message(role="tool", tool_call_id=key, content=text, name=name)


class TurnTests(unittest.TestCase):
    def test_parallel_results_keep_arrival_order_and_question(self):
        messages = [
            user("Кто принял заказ?"), assistant(text="Ира [S1]"),
            user("А когда она его получила?"), assistant("a", "b", text="Проверяю."),
            tool("b", "Вчера"), tool("a", "Утром"),
        ]
        original = deepcopy(messages)
        turn = parse_messages(messages)
        self.assertEqual(messages, original)
        self.assertEqual([x["content"] for x in turn.generation_data()],
                         ["Проверяю.", "Вчера", "Утром"])
        self.assertEqual(resolve_follow_up(turn.query, turn.history),
                         ("Кто принял заказ?\nА когда она его получила?", True))

    def test_old_call_cannot_reply_to_new_question(self):
        messages = [user("Раньше"), assistant("old"), user("Сейчас"), tool("old", "OLD")]
        turn = parse_messages(messages)
        self.assertEqual(turn.current_tool_results, [])
        self.assertNotIn("OLD", str(text_messages(messages)))

    def test_unmatched_and_ambiguous_calls_are_ignored(self):
        examples = [
            [tool(None, "без ID")],
            [tool("x", "без вызова")],
            [tool("x", "слишком рано"), assistant("x")],
            [assistant("x"), tool("x", "ответ"), assistant("x")],
            [assistant("x"), tool("x", "чужое имя", name="other")],
            [assistant("x", "x"), tool("x", "повтор")],
            [assistant("x"), user("другой ход"), assistant("x"), tool("x", "повтор")],
        ]
        for tail in examples:
            with self.subTest(tail=tail):
                turn = parse_messages([user("Вопрос"), *tail])
                self.assertEqual(turn.generation_data(), [])

    def test_only_first_valid_response_is_used(self):
        turn = parse_messages([
            user("Кто?"), assistant("x"), tool("x", " "), tool("x", "Ира"), tool("x", "Юля"),
        ])
        self.assertEqual([r.content for r in turn.current_tool_results], ["Ира"])

    def test_profile_suppresses_only_repeated_recall(self):
        profile = Message(role="system", content=MEMORY_PREFIX + " PROF")
        turn = parse_messages([
            profile, user("Вопрос"), profile, assistant("m", name="recall_memories"),
            tool("m", "DUPLICATE"), assistant("q"), tool("q", "LOOKUP"),
        ])
        self.assertTrue(turn.has_memory)
        self.assertEqual(turn.history, [])
        self.assertEqual(turn.ordered_history, [])
        data = turn.generation_data()
        self.assertEqual([entry["type"] for entry in data], ["profile", "tool"])
        self.assertEqual(data[-1]["content"], "LOOKUP")
        self.assertNotIn("DUPLICATE", str(data))

    def test_intermediate_text_does_not_break_next_followup(self):
        turn = parse_messages([
            user("Срок договора"), assistant("x", text="Ищу"), tool("x", "пять"),
            assistant(text="Пять дней [S1]"), user("А кто его подписал?"),
        ])
        self.assertEqual(len(turn.history), 2)
        self.assertTrue(resolve_follow_up(turn.query, turn.history)[1])
        self.assertEqual(turn.generation_data(), [])

    def test_system_and_developer_are_outside_search(self):
        turn = parse_messages([
            Message(role="system", content="Правило"),
            user("Начало"), assistant(text="Ответ"), user("Вопрос"),
            Message(role="developer", content="Формат"),
        ])
        self.assertEqual([m["role"] for m in turn.history], ["user", "assistant"])
        self.assertEqual([m["content"] for m in turn.system_messages], ["Правило", "Формат"])
        self.assertEqual(turn.ordered_history[-1]["content"], "Формат")

    def test_content_parts_and_invalid_call_shapes(self):
        turn = parse_messages([
            user([{"type": "input_text", "text": "Первая"}, {"type": "image_url"},
                  {"type": "text", "text": "Вторая"}, {"type": []}]),
            Message(role="assistant", tool_calls=[{}, {"id": "a", "function": None}]),
            tool("a", "лишнее"),
        ])
        self.assertEqual(turn.query, "Первая\nВторая")
        self.assertEqual(turn.non_text_messages, 1)
        self.assertEqual(turn.generation_data(), [])

    def test_missing_user(self):
        with self.assertRaises(ValueError):
            parse_messages([assistant(text="Нет вопроса")])

    def test_ollama_has_one_current_question_and_no_fake_user(self):
        turn = parse_messages([user("МОЙ_ВОПРОС"), assistant("a"), tool("a", "DATA")])
        payload = OllamaGenerator().payload(
            turn.query, "[S1] Файл", history=turn.ordered_history, turn_data=turn.generation_data(),
        )
        self.assertEqual([m["role"] for m in payload["messages"]], ["system", "user"])
        self.assertEqual(str(payload).count("МОЙ_ВОПРОС"), 1)
        self.assertIn("[S1] Файл", payload["messages"][-1]["content"])
        self.assertIn("DATA", payload["messages"][-1]["content"])
        self.assertNotIn("DATA", payload["messages"][0]["content"])
