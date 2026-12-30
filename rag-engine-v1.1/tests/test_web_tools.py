import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx

import serve


class WebToolTests(unittest.IsolatedAsyncioTestCase):
    async def request(self, messages, *, tools=None, stream=False, tool_choice=None, upstream_status=200):
        body = serve.Chat(
            model=serve.MODEL_ID, messages=messages, tools=tools,
            stream=stream, tool_choice=tool_choice,
        )
        request = SimpleNamespace(
            state=SimpleNamespace(memory_confirmation=None),
            app=SimpleNamespace(state=SimpleNamespace()),
        )

        def ollama(upstream):
            self.payload = json.loads(upstream.content)
            if upstream_status != 200:
                return httpx.Response(upstream_status)
            message = {"role": "assistant", "content": "Ответ"}
            if self.payload.get("tools"):
                message = {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_1", "function": {"name": "search_web", "arguments": {"query": "Python"}}},
                ]}
            if stream:
                return httpx.Response(200, content="\n".join(map(json.dumps, [
                    {"message": message, "done": False},
                    {"message": {"content": ""}, "done": True, "done_reason": "stop"},
                ])))
            return httpx.Response(200, json={"message": message, "done": True, "done_reason": "stop"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(ollama)) as client:
            request.app.state.client = client
            with patch("serve.get_context", AsyncMock(return_value=("", "chat"))):
                result = await serve.chat(body, request, uuid4())
                if stream:
                    return [chunk async for chunk in result.body_iterator]
                return result["choices"][0]

    async def test_native_web_round_trip(self):
        messages = [{"role": "user", "content": "Найди документацию Python"}]
        tools = [{"type": "function", "function": {"name": name}}
                 for name in ("search_web", "fetch_url", "execute_code")]
        choice = await self.request(messages, tools=tools)
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(self.payload["tools"], tools[:2])
        call = choice["message"]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"query": "Python"})
        messages.extend([choice["message"], {
            "role": "tool", "tool_call_id": call["id"], "content": "https://docs.python.org/",
        }])
        final = await self.request(messages, tools=tools, tool_choice="none")
        self.assertEqual(final["finish_reason"], "stop")
        self.assertNotIn("tools", self.payload)
        self.assertEqual(self.payload["messages"][-3], messages[0])
        self.assertEqual(self.payload["messages"][-2]["tool_calls"][0]["function"]["arguments"],
                         {"query": "Python"})
        self.assertEqual(self.payload["messages"][-1], {
            "role": "tool", "tool_name": "search_web", "content": "https://docs.python.org/",
        })

    async def test_streamed_call_before_done(self):
        chunks = await self.request(
            [{"role": "user", "content": "Найди документацию Python"}],
            tools=[{"type": "function", "function": {"name": "search_web"}}], stream=True,
        )
        events = [json.loads(chunk[6:]) for chunk in chunks[:-1]]
        statuses = [item["event"]["data"] for item in events if "event" in item]
        self.assertEqual(statuses[-1]["description"], "Ищу в интернете…")
        self.assertFalse(statuses[-1]["done"])
        choices = [item["choices"][0] for item in events if "choices" in item]
        first = choices[0]
        self.assertEqual(first["delta"]["tool_calls"][0]["index"], 0)
        self.assertIsNone(first["finish_reason"])
        self.assertEqual(choices[1]["finish_reason"], "tool_calls")
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")

    async def test_statuses_do_not_change_answer(self):
        chunks = await self.request([{"role": "user", "content": "Привет!"}], stream=True)
        events = [json.loads(chunk[6:]) for chunk in chunks[:-1]]
        statuses = [item["event"]["data"] for item in events if "event" in item]
        self.assertEqual([item["description"] for item in statuses],
                         ["Анализирую запрос…", "Думаю…", "Пишу ответ…", "Готово"])
        self.assertTrue(statuses[-1]["done"])
        text = "".join(item["choices"][0]["delta"]["content"] for item in events if "choices" in item)
        self.assertEqual(text, "Ответ")

    async def test_background_task_has_no_statuses(self):
        chunks = await self.request([{"role": "user", "content": "### Task: title"}], stream=True)
        self.assertTrue(all("choices" in json.loads(chunk[6:]) for chunk in chunks[:-1]))

    async def test_stream_error_closes_status(self):
        chunks = await self.request([{"role": "user", "content": "Привет!"}], stream=True, upstream_status=503)
        self.assertTrue(json.loads(chunks[-3][6:])["event"]["data"]["done"])
        self.assertIn("503", json.loads(chunks[-2][6:])["error"]["message"])
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")

    async def test_web_disabled(self):
        choice = await self.request([{"role": "user", "content": "Привет!"}])
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertNotIn("tools", self.payload)
        self.assertNotIn("search_web", self.payload["messages"][0]["content"])
