"""Contract checks without starting a model, Docker or a database."""
import json
import unittest
from unittest.mock import Mock

import httpx

from gpthub.api.app import app
from gpthub.api.responses import completion, confirmation_events, events


class HttpContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_list_models(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/v1/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"][0]["id"], "gpthub-rag")

    async def test_no_anonymous_chat(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post("/v1/chat/completions", json={
                "model": "gpthub-rag", "messages": [{"role": "user", "content": "test"}]
            })
        self.assertEqual(response.status_code, 401)

    async def test_stream_and_completion(self):
        result = completion({}, "ok", stream=False, done=True)
        self.assertEqual(result["choices"][0]["message"]["content"], "ok")
        response = httpx.Response(200, text='{"message":{"content":"ok"},"done":false}\n'
                                           '{"message":{"content":""},"done":true,"done_reason":"stop"}\n')
        log = Mock()
        chunks = [line async for line in events(response, {"id": "test"}, log)]
        self.assertEqual(json.loads(chunks[0][6:])["choices"][0]["delta"]["content"], "ok")
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")
        log.finish.assert_called_once_with("stop")
        self.assertTrue(response.is_closed)

    async def test_memory_confirmation(self):
        result = completion({}, "Запомнил", stream=True, done=True)
        chunks = [line async for line in confirmation_events(result)]
        self.assertEqual(json.loads(chunks[0][6:])["choices"][0]["delta"]["content"], "Запомнил")
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")
