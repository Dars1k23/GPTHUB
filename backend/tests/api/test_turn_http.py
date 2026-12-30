"""Проверка хода от HTTP-запроса до полезной нагрузки Ollama без сети."""

import hashlib
import io
import os
import json
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx
from fastapi import Request

from gpthub.api.app import app
from gpthub.api.auth import MODEL_ID, verified_user
from gpthub.api.responses import events
from gpthub.chat.context_pipeline import ContextPipeline
from gpthub.chat.token_budget import TokenCounter
from gpthub.chat.messages import MEMORY_PREFIX
from tests.chat.test_context_assembler import MockTokenizer
from gpthub.chat.retrieval_policy import chat_context, resolve_follow_up
from gpthub.observability.request_log import RequestLog


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def call(
        self, messages, *, stream=False, failure=None, files=None, broken=False,
        confirmation=None, wrong_signature=False, missing_job=False,
        engine=None, user_id=None, upstream_status=200, config=None,
    ):
        """Только локальный ASGI и имитация HTTP-ответа Ollama."""
        observed = {}
        indexes = Mock()
        jobs = []
        for f in files or []:
            job = Future()
            job.set_result(SimpleNamespace(document_id=f["id"]))
            jobs.append(job)
        indexes.schedule.return_value = [] if missing_job else jobs

        def search(uid, query, history, ids, log, *, structured=False):
            self.assertTrue(structured)
            if failure:
                raise failure
            if engine is not None:
                return chat_context(engine, query, history, ids, log=log, structured=structured)
            observed["followup"] = resolve_follow_up(query, history)
            return None, "chat"

        indexes.search.side_effect = search

        def identity(request: Request):
            request.state.memory_confirmation = confirmation
            raw = json.dumps(files or [], sort_keys=True, separators=(",", ":")).encode()
            request.state.attachments_sha256 = "wrong" if wrong_signature else hashlib.sha256(raw).hexdigest()
            return user_id or uuid4()

        def upstream(request):
            observed["payload"] = json.loads(request.content)
            if broken:
                return httpx.Response(200, json={"error": "test"})
            return httpx.Response(upstream_status, json={
                "prompt_eval_count": 123, "eval_count": 11,
                "message": {"content": "часть"}, "done": True, "done_reason": "length",
            })

        with ThreadPoolExecutor(1) as pool, patch.dict(app.dependency_overrides, {verified_user: identity}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
                pipeline = ContextPipeline(counter=TokenCounter(MockTokenizer()), config=config)
                fake = SimpleNamespace(worker=pool, indexes=indexes, client=client, context_pipeline=pipeline)
                transport = httpx.ASGITransport(app=app, raise_app_exceptions=failure is None)
                with patch.object(app, "state", fake), redirect_stdout(io.StringIO()) as output:
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as api:
                        response = await api.post("/v1/chat/completions", json={
                            "model": MODEL_ID, "messages": messages, "stream": stream, "rag_attachments": files or [],
                        })
        observed["logs"] = [json.loads(line) for line in output.getvalue().splitlines()]
        return response, observed, indexes

    async def test_followup_with_tool(self):
        response, observed, indexes = await self.call([
            {"role": "user", "content": "Кто принял заказ?"},
            {"role": "assistant", "content": "Ира [S1]"},
            {"role": "system", "content": MEMORY_PREFIX + " PROFILE_DATA"},
            {"role": "user", "content": "А когда она его получила?"},
            {"role": "assistant", "tool_calls": [{"id": "x", "function": {"name": "lookup"}}]},
            {"role": "tool", "tool_call_id": "x", "content": "TOOL_DATA"},
        ])
        self.assertEqual(response.status_code, 200)
        search_history = indexes.search.call_args.args[2]
        self.assertEqual([x["role"] for x in search_history], ["user", "assistant"])
        self.assertNotIn("TOOL_DATA", str(search_history))
        self.assertNotIn("PROFILE_DATA", str(search_history))
        sent = observed["payload"]["messages"]
        self.assertEqual([m["role"] for m in sent], ["system", "user", "assistant", "user"])
        for value in ("TOOL_DATA", "PROFILE_DATA", "А когда она его получила?"):
            self.assertIn(value, sent[-1]["content"])
            self.assertEqual(str(sent).count(value), 1)
        self.assertEqual(observed["followup"], ("Кто принял заказ?\nА когда она его получила?", True))

    @patch.dict(os.environ, {"CONTEXT_TRACE": "summary"})
    async def test_mandatory_overflow_before_generation(self):
        for stream in (False, True):
            response, observed, _ = await self.call(
                [{"role": "user", "content": "я" * 9000}], stream=stream,
            )
            self.assertEqual(response.status_code, 413)
            self.assertNotIn("payload", observed)
            self.assertEqual([e["event"] for e in observed["logs"]],
                             ["context.incomplete", "chat.finished"])
            self.assertEqual(observed["logs"][-1]["request_id"], response.headers["x-request-id"])

    async def test_greeting_skips_index(self):
        response, _, indexes = await self.call([{"role": "user", "content": "Привет!"}])
        self.assertEqual(response.status_code, 200)
        indexes.schedule.assert_not_called()

    async def test_search_failure_is_not_attachment_error(self):
        response, _, _ = await self.call([{"role": "user", "content": "Найди договор"}],
                                         failure=KeyError("index"))
        self.assertGreaterEqual(response.status_code, 500)
        self.assertNotIn("вложение", response.text)

    async def test_length_json(self):
        response, _, _ = await self.call([{"role": "user", "content": "Расскажи"}])
        self.assertEqual(response.json()["choices"][0]["finish_reason"], "length")

    async def test_length_sse(self):
        response, _, _ = await self.call([{"role": "user", "content": "Расскажи"}], stream=True)
        lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "data: [DONE]")
        self.assertEqual(json.loads(lines[-2][6:])["choices"][0]["finish_reason"], "length")

    async def test_only_attachment(self):
        files = [{"id": str(uuid4()), "name": "note.txt", "data": "YWJj"}]
        response, observed, indexes = await self.call([{"role": "user", "content": None}], files=files)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(indexes.search.call_args.args[3], [files[0]["id"]])
        self.assertTrue(observed["payload"]["messages"][-1]["content"].strip())

    async def test_invalid_provider_response(self):
        response, _, _ = await self.call([{"role": "user", "content": "Расскажи"}], broken=True)
        self.assertEqual(response.status_code, 502)

    async def test_question_required_without_file(self):
        response, _, indexes = await self.call([{"role": "user", "content": ""}])
        self.assertEqual(response.status_code, 400)
        indexes.schedule.assert_not_called()

    async def test_old_tool_not_sent_to_provider(self):
        response, observed, _ = await self.call([
            {"role": "user", "content": "Первый вопрос"},
            {"role": "assistant", "tool_calls": [{"id": "x", "function": {"name": "lookup"}}]},
            {"role": "user", "content": "Следующий вопрос"},
            {"role": "tool", "tool_call_id": "x", "content": "OLD_RESULT"},
        ])
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("OLD_RESULT", str(observed["payload"]))

    async def test_confirmation_skips_index_and_model(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                response, observed, indexes = await self.call(
                    [{"role": "user", "content": "Запомни"}],
                    confirmation="Запомнил", stream=stream,
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn("Запомнил", response.text)
                self.assertNotIn("payload", observed)
                indexes.schedule.assert_not_called()

    async def test_unverified_file_never_reaches_index(self):
        files = [{"id": str(uuid4()), "name": "file.txt", "data": "YWJj"}]
        response, observed, indexes = await self.call(
            [{"role": "user", "content": "Привет"}], files=files, wrong_signature=True,
        )
        self.assertEqual(response.status_code, 401)
        indexes.schedule.assert_not_called()
        self.assertNotIn("payload", observed)

    async def test_missing_job_never_expands_search(self):
        files = [{"id": str(uuid4()), "name": "file.txt", "data": "YWJj"}]
        response, observed, indexes = await self.call(
            [{"role": "user", "content": "Документ"}], files=files, missing_job=True,
        )
        self.assertEqual(response.status_code, 503)
        indexes.search.assert_not_called()
        self.assertNotIn("payload", observed)

    async def test_stream_error_has_no_success_marker(self):
        for line in ('{"message":{"content":"часть"},"done":false}', 'not_json',
                     '{"error":"INTERNAL_TEXT"}', '{"done":true}'):
            with self.subTest(line=line):
                reply = httpx.Response(200, text=line)
                log = Mock()
                output = [event async for event in events(reply, {}, log)]
                self.assertIn("upstream_error", output[-1])
                self.assertNotIn("INTERNAL_TEXT", str(output))
                self.assertNotIn("[DONE]", str(output))
                log.finish.assert_called_once_with("error")
                self.assertTrue(reply.is_closed)

    async def test_cancelled_stream_closes_upstream(self):
        reply = httpx.Response(200, text='{"message":{"content":"часть"},"done":false}')
        log = Mock()
        stream = events(reply, {}, log)
        self.assertIn("часть", await anext(stream))
        await stream.aclose()
        log.finish.assert_called_once_with("cancelled")
        self.assertTrue(reply.is_closed)

    def test_log_keeps_length_without_text(self):
        output = io.StringIO()
        with redirect_stdout(output):
            RequestLog("PRIVATE_SENTINEL").finish("stop")
        self.assertEqual(json.loads(output.getvalue())["query_chars"], 16)
        self.assertNotIn("PRIVATE_SENTINEL", output.getvalue())
