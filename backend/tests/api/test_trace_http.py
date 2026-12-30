"""Локальная проверка цепочки от HTTP до [S1]. При прямом запуске показываем журнал."""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from tests.api import test_turn_http
from tests.rag.test_index_state import engine


async def run_turn(*, stream=False, status=200, other_user=False, score=None):
    """Временные SQLite и Qdrant. Эмбеддинги и HTTP-ответ Ollama имитируем."""
    uid = uuid4()
    config = {
        "CONTEXT_TRACE": "summary",
        "RAG_TRACE": "candidates", "RAG_TRACE_FILENAMES": "1",
        "RAG_TRACE_USER_ID": str(uuid4() if other_user else uid),
    }
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, config):
        root = Path(tmp)
        path = root / "notes.txt"
        path.write_text("Учебный проект ALPHA_538. Внутренний текст PRIVATE_DATA.")
        with engine(root) as rag:
            rag.index_file(path)
            query = "ALPHA_538"
            if score is not None:
                query = "Как работает проект?"
                rag.embedding_model.embed_query = lambda q: [score, (1 - score ** 2) ** 0.5]
            response, observed, _ = await test_turn_http.ApiTests().call(
                [{"role": "user", "content": query}], engine=rag,
                user_id=uid, stream=stream, upstream_status=status,
            )
    return response, observed


class TraceHttpTests(unittest.IsolatedAsyncioTestCase):
    def check_logs(self, observed, references, *, chunks=True):
        records = observed["logs"]
        expected = ["rag.chunk"] if chunks else []
        self.assertEqual([e["event"] for e in records],
                         expected + ["context.assembled", "chat.finished"])
        self.assertEqual(len({e["request_id"] for e in records}), 1)
        assembled, summary = records[-2:]
        self.assertEqual(assembled["reference_count"], references)
        self.assertEqual(assembled["used_tokens"], summary["assembled_input_tokens"])
        self.assertLessEqual(assembled["used_tokens"], assembled["input_budget"])
        return (records[0] if chunks else None), summary

    async def test_source_in_payload_and_matching_ids(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                response, observed = await run_turn(stream=stream)
                self.assertEqual(response.status_code, 200)
                row, summary = self.check_logs(observed, 1)
                self.assertEqual(row["event"], "rag.chunk")
                self.assertEqual(row["label"], "S1")
                self.assertEqual(row["prompt_label"], "S1")
                self.assertEqual(summary["ollama_eval_count"], 11)
                self.assertEqual(summary["ollama_prompt_eval_count"], 123)
                self.assertEqual(summary["prompt_token_delta"], 123 - summary["assembled_input_tokens"])
                self.assertEqual(row["filename"], "notes.txt")
                self.assertTrue(row["sent"])
                self.assertIn('[S1] "notes.txt"', observed["payload"]["messages"][-1]["content"])
                self.assertEqual(summary["event"], "chat.finished")
                self.assertEqual(summary["selected_mode"], "bm25")
                self.assertEqual(summary["sent_fragments"], 1)
                self.assertEqual(summary["finish_reason"], "length")
                rid = response.headers["X-Request-ID"]
                self.assertEqual(rid, summary["request_id"])
                self.assertEqual(rid, row["request_id"])
                self.assertIn("chatcmpl-" + rid, response.text)
                self.assertNotIn("PRIVATE_DATA", str(observed["logs"]))
                self.assertNotIn("ALPHA_538", str(observed["logs"]))

    async def test_other_account_sees_only_summary(self):
        _, observed = await run_turn(other_user=True)
        _, summary = self.check_logs(observed, 1, chunks=False)
        self.assertEqual(summary["sent_fragments"], 1)
        for key in ("notes.txt", "document_id", "chunk_id", "user_id"):
            self.assertNotIn(key, str(observed["logs"]))

    async def test_context_rejected_before_provider(self):
        response, observed = await run_turn(score=0.1)
        self.assertEqual(response.status_code, 200)
        row, summary = self.check_logs(observed, 0)
        self.assertEqual(summary["mode"], "chat")
        self.assertEqual(summary["selected_mode"], "dense")
        self.assertEqual(summary["decision"], "below_threshold")
        self.assertIsNone(row["prompt_label"])
        self.assertEqual(row["label"], "S1")
        self.assertEqual(summary["built_fragments"], 1)
        self.assertFalse(row["sent"])
        self.assertEqual(summary["sent_fragments"], 0)
        self.assertEqual(summary["context_tokens"], 0)
        self.assertNotIn("[S1]", observed["payload"]["messages"][-1]["content"])

    async def test_upstream_failure_has_no_confirmed_delivery(self):
        response, observed = await run_turn(status=503)
        self.assertEqual(response.status_code, 502)
        row, summary = self.check_logs(observed, 1)
        self.assertEqual(response.headers["X-Request-ID"], summary["request_id"])
        self.assertEqual(summary["finish_reason"], "error")
        self.assertEqual(summary["built_fragments"], 1)
        self.assertFalse(summary["upstream_accepted"])
        self.assertEqual(row["label"], "S1")
        self.assertNotIn("ollama_prompt_eval_count", summary)
        self.assertEqual(summary["sent_fragments"], 0)
        self.assertFalse(row["sent"])

    @patch.dict(os.environ, {"CONTEXT_TRACE": "summary"})
    async def test_greeting_and_confirmation(self):
        for confirmation, reason in ((None, "chat_only"), ("Запомнил", "memory_confirmation")):
            response, observed, _ = await test_turn_http.ApiTests().call(
                [{"role": "user", "content": "Привет!"}], confirmation=confirmation, stream=True,
            )
            if confirmation:
                summary, = observed["logs"]
                self.assertEqual(summary["event"], "chat.finished")
            else:
                _, summary = self.check_logs(observed, 0, chunks=False)
            self.assertEqual(summary["decision"], reason)
            self.assertEqual(summary["request_id"], response.headers["x-request-id"])
            self.assertEqual(summary["candidate_count"], 0)
            self.assertEqual(summary["sent_fragments"], 0)


if __name__ == "__main__":
    # Две демонстрации без доступа к серверу и личным документам.
    for value in (None, 0.1):
        reply, example = asyncio.run(run_turn(score=value))
        reply.raise_for_status()
        for event in example["logs"]:
            print(json.dumps(event, ensure_ascii=False, indent=2))
