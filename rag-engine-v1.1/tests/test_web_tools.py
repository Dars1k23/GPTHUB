import hashlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import httpx
import numpy as np
from fastapi import HTTPException

import serve
from src.tools import VISUALIZATION, arguments, skills


class WebToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.encoder = Mock()
        self.encoder.embed_texts.side_effect = lambda texts: np.array(
            [[1, 0] if "математика" in text else [0, 1] for text in texts]
        )
        self.encoder.embed_query.return_value = np.array([1, 0])
        self.index = skills.SkillIndex(self.encoder)
        self.encoder.embed_texts.reset_mock()

    async def request(self, messages, *, tools=None, stream=False, tool_choice=None, upstream_status=200,
                      catalog=(), signed=True, counts=None):
        body = serve.Chat(
            model=serve.MODEL_ID, messages=messages, tools=tools,
            stream=stream, tool_choice=tool_choice, rag_skills=list(catalog),
        )
        digest = hashlib.sha256(json.dumps(
            catalog, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        request = SimpleNamespace(
            state=SimpleNamespace(memory_confirmation=None, skills_sha256=digest if signed else ""),
            app=SimpleNamespace(state=SimpleNamespace(
                worker=None, indexes=SimpleNamespace(skills=self.index),
            )),
        )

        def ollama(upstream):
            self.payload = json.loads(upstream.content)
            if upstream_status == 400:
                return httpx.Response(400, json={"error": "the prompt is longer than the context length"})
            if upstream_status != 200:
                return httpx.Response(upstream_status)
            message = {"role": "assistant", "content": "Ответ"}
            names = [tool["function"]["name"] for tool in self.payload.get("tools", [])]
            if skills.NAME in names:
                message = {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": skills.NAME, "arguments": {"id": "tutor"}}},
                ]}
            elif VISUALIZATION in names:
                message = {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "draw", "function": {"name": VISUALIZATION, "arguments": {
                        "title": "График", "html": '<input type="range">', "libraries": ["chartjs"],
                    }}},
                ]}
            elif "search_web" in names:
                message = {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_1", "function": {"name": "search_web", "arguments": {"query": "Python"}}},
                ]}
            metrics = counts or {}
            if stream:
                return httpx.Response(200, content="\n".join(map(json.dumps, [
                    {"message": message, "done": False},
                    {"message": {"content": ""}, "done": True, "done_reason": "stop", **metrics},
                ])))
            return httpx.Response(200, json={"message": message, "done": True, "done_reason": "stop", **metrics})

        async with httpx.AsyncClient(transport=httpx.MockTransport(ollama)) as client:
            request.app.state.client = client
            with patch("serve.get_context", AsyncMock(return_value=("", "chat"))):
                result = await serve.chat(body, request, uuid4())
                if stream:
                    return [chunk async for chunk in result.body_iterator]
                self.usage = result.get("usage")
                return result["choices"][0]

    async def test_skill_shortlist_and_native_round_trip(self):
        tools = [{"type": "function", "function": {"name": skills.NAME}}]
        catalog = [
            {"id": name, "name": name, "description": "письма"} for name in ("a", "b", "c")
        ] + [{"id": "tutor", "name": "Уроки", "description": "математика"}]
        messages = [{"role": "user", "content": "Как решить уравнение?"}]
        first = await self.request(messages, tools=tools, catalog=catalog)
        function = self.payload["tools"][0]["function"]
        self.assertEqual(function["parameters"]["properties"]["id"]["enum"], ["tutor", "a", "b"])
        self.assertNotIn("c —", function["description"])
        call = first["message"]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"id": "tutor"})
        messages += [first["message"], {
            "role": "tool", "tool_call_id": call["id"], "content": '{"content":"Объясняй пошагово"}',
        }]
        final = await self.request(messages, tools=tools, catalog=catalog)
        self.assertEqual(final["finish_reason"], "stop")
        self.assertNotIn("tools", self.payload)
        self.assertEqual(self.payload["messages"][-1]["tool_name"], skills.NAME)
        self.encoder.embed_query.assert_called_once_with("Как решить уравнение?")
        with self.assertRaises(HTTPException) as error:
            await self.request(messages, tools=tools, catalog=catalog[:-1])
        self.assertEqual(error.exception.status_code, 403)

    async def test_skill_permissions_and_description_refresh(self):
        tools = [{"type": "function", "function": {"name": skills.NAME}}]
        catalog = [{"id": "tutor", "name": "Уроки", "description": "математика"}]
        messages = [{"role": "user", "content": "Что такое предел?"}]
        with self.assertRaises(HTTPException) as error:
            await self.request(messages, tools=tools, catalog=catalog, signed=False)
        self.assertEqual(error.exception.status_code, 401)
        await self.request(messages, tools=tools, catalog=catalog, tool_choice="none")
        self.encoder.embed_query.assert_not_called()
        for _ in range(2):
            await self.request(messages, tools=tools, catalog=catalog)
        self.encoder.embed_texts.assert_called_once()
        catalog[0]["description"] = "математика и физика"
        await self.request(messages, tools=tools, catalog=catalog)
        self.assertEqual(self.encoder.embed_texts.call_count, 2)
        await self.request(messages, tools=tools)
        self.assertNotIn("tools", self.payload)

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

    async def test_context_remaining_from_last_ollama_chunk(self):
        messages = [{"role": "user", "content": "Привет!"}]
        counts = {"prompt_eval_count": 2000, "eval_count": 192}
        chunks = await self.request(messages, stream=True, counts=counts)
        status = json.loads(chunks[-3][6:])["event"]["data"]
        self.assertIn("6\u202f000 из 8\u202f192", status["description"])
        usage = json.loads(chunks[-2][6:])["usage"]
        self.assertEqual(usage, {
            "prompt_tokens": 2000, "completion_tokens": 192, "total_tokens": 2192,
            "context_window": 8192, "context_remaining": 6000,
        })
        await self.request(messages, counts=counts)
        self.assertEqual(self.usage, usage)
        await self.request(messages, counts={"prompt_eval_count": 8100, "eval_count": 120})
        self.assertEqual(self.usage["context_remaining"], 0)
        await self.request(messages, counts={"prompt_eval_count": 100})
        self.assertIsNone(self.usage)

    async def test_background_task_has_no_statuses(self):
        chunks = await self.request([{"role": "user", "content": "### Task: title"}], stream=True)
        self.assertTrue(all("choices" in json.loads(chunk[6:]) for chunk in chunks[:-1]))

    async def test_stream_error_closes_status(self):
        chunks = await self.request([{"role": "user", "content": "Привет!"}], stream=True, upstream_status=503)
        self.assertTrue(json.loads(chunks[-3][6:])["event"]["data"]["done"])
        self.assertIn("503", json.loads(chunks[-2][6:])["error"]["message"])
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")

    async def test_context_limit_error_is_explained(self):
        chunks = await self.request([{"role": "user", "content": "Привет!"}], stream=True, upstream_status=400)
        self.assertIn("окно контекста", json.loads(chunks[-2][6:])["error"]["message"])

    async def test_visualization_without_web_search(self):
        messages = [{"role": "user", "content": "Покажи интерактивный график"}]
        tools = [{"type": "function", "function": {"name": VISUALIZATION}}]
        chunks = await self.request(messages, tools=tools, stream=True)
        events = [json.loads(chunk[6:]) for chunk in chunks[:-1]]
        statuses = [item["event"]["data"]["description"] for item in events if "event" in item]
        self.assertIn("Создаю визуализацию…", statuses)
        self.assertNotIn("Ищу в интернете…", statuses)
        self.assertNotIn("search_web", self.payload["messages"][0]["content"])
        choices = [item["choices"][0] for item in events if "choices" in item]
        call = choices[0]["delta"]["tool_calls"][0]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        args = json.loads(call["function"]["arguments"])
        self.assertEqual(args["html"], '<input type="range">')
        self.assertEqual(args["libraries"], ["chartjs"])
        messages.extend([choices[0]["delta"], {
            "role": "tool", "tool_call_id": call["id"], "content": '{"status":"accepted"}',
        }])
        final = await self.request(messages, tools=tools)
        self.assertEqual(final["finish_reason"], "stop")
        self.assertNotIn("tools", self.payload)
        self.assertEqual(self.payload["messages"][-2]["tool_calls"][0]["function"]["arguments"], args)
        self.assertEqual(self.payload["messages"][-1]["tool_name"], VISUALIZATION)

    def test_visualization_limits(self):
        for invalid in ({"title": " "}, {"html": "я" * 131073}, {"libraries": ["external"]}):
            with self.subTest(field=next(iter(invalid))), self.assertRaises(ValueError):
                arguments({"name": VISUALIZATION, "arguments": {
                    "title": "График", "html": "<canvas></canvas>", **invalid,
                }})

    async def test_show_previous_diagram_again(self):
        tools = [{"type": "function", "function": {"name": VISUALIZATION}}]
        previous = {"title": "Блок-схема", "html": "<div>Старт</div>"}
        messages = [
            {"role": "user", "content": "Нарисуй блок-схему"},
            {"role": "assistant", "tool_calls": [
                {"id": "old", "function": {"name": VISUALIZATION, "arguments": json.dumps(previous)}},
            ]},
            {"role": "tool", "tool_call_id": "old", "content": '{"status":"accepted"}'},
            {"role": "assistant", "content": "Схема готова."},
            {"role": "user", "content": "а сама блоксхема где?"},
        ]
        chunks = await self.request(messages, tools=tools, stream=True, upstream_status=503)
        call = json.loads(chunks[1][6:])["choices"][0]["delta"]["tool_calls"][0]
        self.assertNotEqual(call["id"], "old")
        self.assertEqual(json.loads(call["function"]["arguments"]), previous)
        self.assertEqual(json.loads(chunks[2][6:])["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")
        messages.extend([
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": '{"status":"accepted"}'},
        ])
        final = await self.request(messages, tools=tools, upstream_status=503)
        self.assertEqual(final["finish_reason"], "stop")
        self.assertNotIn(previous["html"], final["message"]["content"])

    async def test_replay_respects_permissions_and_edits(self):
        tools = [{"type": "function", "function": {"name": VISUALIZATION}}]
        messages = [
            {"role": "user", "content": "Нарисуй схему"},
            {"role": "assistant", "tool_calls": [
                {"id": "old", "function": {"name": VISUALIZATION, "arguments": {
                    "title": "Схема", "html": "<div>Старт</div>",
                }}},
            ]},
            {"role": "tool", "tool_call_id": "old", "content": '{"status":"accepted"}'},
            {"role": "user", "content": "Где схема?"},
        ]
        for options in ({}, {"tools": tools, "tool_choice": "none"}):
            final = await self.request(messages, **options)
            self.assertEqual(final["finish_reason"], "stop")
        messages[-1]["content"] = "Покажи схему ещё раз с синими стрелками"
        await self.request(messages, tools=tools)
        self.assertEqual(self.payload["messages"][-1]["content"], messages[-1]["content"])

    async def test_web_disabled(self):
        choice = await self.request([{"role": "user", "content": "Привет!"}])
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertNotIn("tools", self.payload)
        self.assertNotIn("search_web", self.payload["messages"][0]["content"])
