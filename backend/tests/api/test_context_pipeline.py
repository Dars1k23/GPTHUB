"""Интеграция сборщика с HTTP, логами и нумерацией источников."""

import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from gpthub.chat.context_pipeline import ContextPipeline
from gpthub.chat.messages import Message, parse_messages
from gpthub.chat.token_budget import TokenBudgetConfig, TokenCounter
from tests.api import test_turn_http
from tests.chat.test_context_assembler import MockTokenizer
from tests.rag.test_retrieval_trace import point, search_engine


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.uid = uuid4()
        self.api = test_turn_http.ApiTests()
        self.config = TokenBudgetConfig(context_window=1200, output_reserve=200, safety_margin=100)
        self.counter = TokenCounter(MockTokenizer())
        self.query = "Что в документах?"
        self.rag = search_engine([
            point("Длинный фрагмент " * 85, "big", file="first.txt"),
            point("Короткий ответ.", "small", doc="doc2", file="second.txt"),
        ])
        self.enterContext(patch.dict(os.environ, {
            "RAG_TRACE": "candidates", "RAG_TRACE_USER_ID": str(self.uid),
            "CONTEXT_TRACE": "summary", "RAG_TRACE_FILENAMES": "0",
        }))

    async def run_api(self, **kwargs):
        return await self.api.call(
            [{"role": "user", "content": self.query}],
            engine=self.rag, user_id=self.uid, config=self.config, **kwargs,
        )

    def test_reference_links_to_the_retained_chunk(self):
        result = self.rag.search(self.query).context_result
        turn = parse_messages([Message(role="user", content=self.query)])
        prepared = ContextPipeline(counter=self.counter, config=self.config).prepare(
            query=self.query, turn=turn, rag_result=result, system_prompt="Ответь кратко.",
        )
        self.assertEqual(prepared.label_map, {"S2": "S1"})
        self.assertEqual(prepared.references["S1"][0].chunk_id, "small")
        self.assertEqual(prepared.assembly.references, {"S1": "rag:2"})

    async def test_source_renumbering_and_real_payload(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                response, seen, _ = await self.run_api(stream=stream)
                self.assertEqual(response.status_code, 200)
                big, small, assembly, final = seen["logs"]
                self.assertEqual([big["label"], small["label"]], ["S1", "S2"])
                self.assertIsNone(big["prompt_label"])
                self.assertFalse(big["sent"])
                self.assertEqual(small["prompt_label"], "S1")
                self.assertTrue(small["sent"])
                self.assertEqual(final["sent_fragments"], 1)
                payload = seen["payload"]
                prompt = payload["messages"][-1]["content"]
                self.assertIn('[S1] "second.txt"', prompt)
                self.assertNotIn("first.txt", prompt)
                self.assertNotIn("second.txt", str(seen["logs"]))
                self.assertEqual(prompt.count(self.query), 1)
                self.assertEqual(payload["options"]["num_ctx"], 1200)
                self.assertEqual(payload["options"]["num_predict"], 200)
                self.assertEqual(assembly["input_budget"], 900)
                self.assertEqual(self.counter.count_messages(payload["messages"]), assembly["used_tokens"])
                self.assertLessEqual(assembly["used_tokens"], 900)

    @patch.dict(os.environ, {"CONTEXT_TRACE": "off"})
    async def test_chunk_mapping_without_context_trace(self):
        _, seen, _ = await self.run_api()
        big, small, summary = seen["logs"]
        self.assertEqual(small["prompt_label"], "S1")
        self.assertFalse(big["sent"])
        self.assertEqual(summary["sent_fragments"], 1)

    async def test_every_document_excluded(self):
        self.rag = search_engine([point("Большой текст " * 110, "long")])
        reply, seen, _ = await self.run_api()
        self.assertEqual(reply.status_code, 200)
        row, assembly, summary = seen["logs"]
        self.assertFalse(row["sent"])
        self.assertIsNone(row["prompt_label"])
        self.assertEqual(summary["mode"], "context_excluded")
        self.assertEqual(summary["selected_mode"], "dense")
        self.assertEqual(summary["sent_fragments"], 0)
        self.assertEqual(assembly["reference_count"], 0)
        self.assertNotIn("[S1]", str(seen["payload"]))

    @patch.dict(os.environ, {"CONTEXT_TRACE": "detailed"})
    async def test_detailed_access_is_scoped(self):
        _, seen, _ = await self.run_api()
        self.assertIn("context.decision", [e["event"] for e in seen["logs"]])
        self.assertNotIn("Короткий ответ", str(seen["logs"]))
        self.uid = uuid4()
        _, seen, _ = await self.run_api()
        self.assertEqual([e["event"] for e in seen["logs"]], ["context.assembled", "chat.finished"])

    async def test_required_tool_overflow(self):
        messages = [
            {"role": "user", "content": "Проверь результат"},
            {"role": "assistant", "tool_calls": [{"id": "t", "function": {"name": "lookup"}}]},
            {"role": "tool", "tool_call_id": "t", "content": "PRIVATE_TOOL" * 100},
        ]
        response, seen, _ = await self.api.call(messages, config=self.config)
        self.assertEqual(response.status_code, 413)
        self.assertNotIn("payload", seen)
        self.assertNotIn("PRIVATE_TOOL", str(seen["logs"]))

    def test_budget_config(self):
        env = {"OLLAMA_NUM_CTX": "1200", "OLLAMA_NUM_PREDICT": "200", "CONTEXT_SAFETY_MARGIN": "100"}
        with patch.dict(os.environ, env):
            self.assertEqual(TokenBudgetConfig.from_env(), self.config)
            for value in ("0", "-1", "1100", "не число"):
                with self.subTest(value=value), patch.dict(os.environ, {"OLLAMA_NUM_PREDICT": value}):
                    with self.assertRaises(ValueError):
                        TokenBudgetConfig.from_env()
