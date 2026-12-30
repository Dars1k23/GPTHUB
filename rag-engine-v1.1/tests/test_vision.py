import base64
import hashlib
import json
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import numpy as np
from fastapi import HTTPException
from PIL import Image

import serve
from src.tools import VISUALIZATION, diagram, skills
from src.vision import image_data, prepare_images


def picture(color="red", size=(40, 20), orientation=None):
    buffer = BytesIO()
    image = Image.new("RGB", size, color)
    if orientation:
        image.getexif()[274] = orientation
        image.save(buffer, "JPEG", exif=image.getexif())
        mime = "image/jpeg"
    else:
        image.save(buffer, "PNG")
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buffer.getvalue()).decode()


def image_part(url):
    return {"type": "image_url", "image_url": {"url": url}}


class VisionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.encoder = SimpleNamespace(
            embed_texts=lambda texts: np.array([[1, 0] if text in diagram.DRAW else [0, 1] for text in texts]),
            embed_query=lambda query: np.array([1, 0]),
        )
        self.index = skills.SkillIndex(self.encoder)

    async def request(self, messages, *, stream=False, attachments=(), tools=None):
        body = serve.Chat(model=serve.MODEL_ID, messages=messages, stream=stream,
                          rag_attachments=list(attachments), tools=tools)
        digest = hashlib.sha256(json.dumps(
            body.rag_attachments, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        request = SimpleNamespace(
            state=SimpleNamespace(memory_confirmation=None, attachments_sha256=digest),
            app=SimpleNamespace(state=SimpleNamespace(worker=None, indexes=SimpleNamespace(skills=self.index))),
        )

        def ollama(upstream):
            self.payload = json.loads(upstream.content)
            result = {"message": {"content": "Вижу снимок"}, "done": True, "done_reason": "stop"}
            if "format" in self.payload:
                result.update(prompt_eval_count=2000, eval_count=500)
                result["message"]["content"] = json.dumps({
                    "title": "Схема", "summary": "Два связанных блока.",
                    "nodes": [
                        {"label": "Вход", "row": 1, "detail": "Получает запрос."},
                        {"label": "Выход", "row": 2, "detail": "Возвращает ответ."},
                    ],
                    "edges": [{"source": 1, "target": 2}],
                })
            return httpx.Response(200, json=result)

        async with httpx.AsyncClient(transport=httpx.MockTransport(ollama)) as client:
            request.app.state.client = client
            context = ("[S1] Тестовый документ", "dense") if attachments else ("", "chat")
            with patch("serve.get_context", AsyncMock(return_value=context)) as search:
                response = await serve.chat(body, request, uuid4())
                if stream:
                    response = [chunk async for chunk in response.body_iterator]
                self.searched = search.called
                return response

    async def test_images_with_and_without_caption(self):
        images = [image_part(picture()), {"type": "input_image", "image_url": picture("blue")}]
        for caption in ("", "Сравни фотографии"):
            content = [{"type": "text", "text": caption}, *images]
            events = await self.request([{"role": "user", "content": content}], stream=True)
            self.assertFalse(self.searched)
            message = self.payload["messages"][-1]
            self.assertEqual(message["role"], "user")
            self.assertTrue(message["content"])
            if caption:
                self.assertEqual(message["content"], caption)
            self.assertEqual(len(message["images"]), 2)
            self.assertNotIn("data:image", json.dumps(self.payload))
            for encoded, color in zip(message["images"], [(255, 0, 0), (0, 0, 255)]):
                with Image.open(BytesIO(base64.b64decode(encoded))) as image:
                    self.assertEqual(image.getpixel((0, 0)), color)
            self.assertIn("Анализирую изображение", "".join(events))
            self.assertIn("Вижу снимок", "".join(events))

    async def test_follow_up_keeps_photo_on_original_turn(self):
        await self.request([
            {"role": "user", "content": [image_part(picture())]},
            {"role": "assistant", "content": "На снимке круг."},
            {"role": "user", "content": "Какого он цвета?"},
        ])
        messages = self.payload["messages"]
        self.assertIn("images", messages[-3])
        self.assertNotIn("images", messages[-1])
        self.assertEqual(messages[-1]["content"], "Какого он цвета?")

    async def test_photo_and_document_are_both_available(self):
        await self.request([{"role": "user", "content": [
            {"type": "text", "text": "Сравни фото с документом"}, image_part(picture()),
        ]}], attachments=[{"id": str(uuid4()), "name": "example.txt", "data": "dGVzdA=="}])
        self.assertTrue(self.searched)
        message = self.payload["messages"][-1]
        self.assertIn("[S1] Тестовый документ", message["content"])
        self.assertEqual(len(message["images"]), 1)

    async def test_too_many_new_photos_are_not_silently_dropped(self):
        with self.assertRaises(HTTPException) as error:
            await self.request([{"role": "user", "content": [image_part(picture())] * 5}])
        self.assertEqual(error.exception.status_code, 400)
        self.assertFalse(hasattr(self, "payload"))

    async def test_invalid_images_do_not_reach_ollama(self):
        for url in ("https://example.org/1.jpg", "data:image/png;base64,%%%", "data:image/png;base64,YQ=="):
            with self.subTest(url=url), self.assertRaises(HTTPException) as error:
                await self.request([{"role": "user", "content": [image_part(url)]}])
            self.assertEqual(error.exception.status_code, 400)
        self.assertFalse(hasattr(self, "payload"))

    def test_orientation_size_and_metadata(self):
        encoded = image_data(picture(size=(2000, 1000), orientation=6), 1200)
        with Image.open(BytesIO(base64.b64decode(encoded))) as image:
            self.assertEqual(image.size, (600, 1200))
            self.assertFalse(image.getexif())

    def test_only_recent_images_are_sent(self):
        turns = [{"role": "user", "images": [picture()]} for _ in range(5)]
        prepare_images(turns)
        self.assertNotIn("images", turns[0])
        self.assertTrue(all("images" in message for message in turns[1:]))

    async def test_diagram_from_photo_uses_approved_visualization_tool(self):
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "Проанализируй картинку и создай интерактивную схему"},
            image_part(picture()),
        ]}]
        tools = [{"type": "function", "function": {"name": VISUALIZATION}}]
        chunks = await self.request(messages, tools=tools, stream=True)
        self.assertIn("format", self.payload)
        self.assertNotIn("tools", self.payload)
        self.assertFalse(self.payload["stream"])
        choices = [item["choices"][0] for item in map(lambda s: json.loads(s[6:]), chunks[:-1])
                   if "choices" in item]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        delta = choices[0]["delta"]
        self.assertEqual(delta["content"], "Два связанных блока.")
        call = delta["tool_calls"][0]
        self.assertEqual(call["function"]["name"], VISUALIZATION)
        self.assertIn("diagram-node", json.loads(call["function"]["arguments"])["html"])
        delta["usage"] = json.loads(chunks[-2][6:])["usage"]
        self.assertEqual(delta["usage"]["context_remaining"], 5692)
        messages.extend([delta, {
            "role": "tool", "tool_call_id": call["id"], "content": '{"status":"accepted"}',
        }])
        final = await self.request(messages, tools=tools)
        self.assertEqual(final["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("<script>", final["choices"][0]["message"]["content"])
        confirmation = await self.request(messages, tools=tools, stream=True)
        self.assertIn("5\u202f692", confirmation[0])
        self.assertNotIn("usage", confirmation[1])

    async def test_photo_metadata_and_semantic_diagram_routing(self):
        query = "проанализируй мне схему и сделай такую де интерактивную"
        messages = [{"role": "user", "content": [
            {"type": "text", "text": '<attached_files>\n<file name="photo.jpg"/>\n</attached_files>\n' + query},
            image_part(picture()),
        ]}]
        tools = [{"type": "function", "function": {"name": VISUALIZATION}}]
        result = await self.request(messages, tools=tools)
        self.assertEqual(self.payload["messages"][-1]["content"], query)
        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(result["choices"][0]["message"]["content"], "Два связанных блока.")
        self.encoder.embed_query = lambda query: np.array([0, 1])
        messages[0]["content"][0]["text"] = "Объясни, что здесь происходит"
        result = await self.request(messages, tools=tools)
        self.assertNotIn("format", self.payload)
        self.assertEqual(result["choices"][0]["message"]["content"], "Вижу снимок")

    async def test_diagram_follow_up_requires_tool_permission(self):
        messages = [
            {"role": "user", "content": [image_part(picture())]},
            {"role": "assistant", "content": "На снимке два блока."},
            {"role": "user", "content": "Создай схему то"},
        ]
        await self.request(messages)
        self.assertNotIn("format", self.payload)
        tools = [{"type": "function", "function": {"name": VISUALIZATION}}]
        result = await self.request(messages, tools=tools)
        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
        self.assertIn("images", self.payload["messages"][-3])

    def test_graph_rejects_dangling_links_and_escapes_markup(self):
        graph = diagram.Diagram.model_validate({
            "title": "Схема", "summary": "Тест",
            "nodes": [
                {"label": "Вход", "detail": "</script><script>1</script>", "row": 1},
                {"label": "Выход", "detail": "Готово", "row": 2},
            ],
            "edges": [{"source": 1, "target": 2}],
        })
        self.assertEqual(diagram.render(graph)["html"].count("</script>"), 1)
        graph.edges[0].target = 3
        with self.assertRaises(ValueError):
            diagram.render(graph)
