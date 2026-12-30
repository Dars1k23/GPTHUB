"""Длинный диалог, повторный подсчёт и отбор по целым ходам."""

import unittest
from unittest.mock import Mock

from gpthub.chat.context_pipeline import ContextPipeline
from gpthub.chat.messages import ParsedConversation
from gpthub.chat.token_budget import TokenCounter
from tests.chat.test_context_assembler import MockTokenizer


class ScalingTests(unittest.TestCase):
    def prepare(self, turns):
        history = [
            {"role": role, "content": "Текст"}
            for _ in range(turns) for role in ("user", "assistant")
        ]
        tokenizer = Mock(wraps=MockTokenizer())
        pipeline = ContextPipeline(counter=TokenCounter(tokenizer))
        turn = ParsedConversation(query="Что?", history=history)
        result = pipeline.prepare(
            query=turn.query, turn=turn, rag_result=None, system_prompt="Тест",
        ).assembly
        self.assertEqual(result.token_count, TokenCounter(MockTokenizer()).count_messages(result.messages))
        self.assertLessEqual(result.token_count, result.token_budget)
        return result, tokenizer.apply_chat_template.call_count

    def test_long_history_is_trimmed_in_batches(self):
        result, calls = self.prepare(500)
        # 19 обязательных токенов, затем 18 на каждую полную пару.
        pairs = (result.token_budget - 19) // 18
        self.assertEqual(result.selected_ids, tuple(f"history:{i}" for i in range(1000 - 2 * pairs, 1000)))
        self.assertLessEqual(calls, 12)

    def test_no_recount_when_nothing_changed(self):
        self.assertEqual(self.prepare(0)[1], 1)
        self.assertEqual(self.prepare(10)[1], 2)
