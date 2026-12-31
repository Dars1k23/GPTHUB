"""Signed ASGI requests with a real MemoryEngine and a stub Ollama endpoint."""

import hashlib
import json
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx
import jwt

from gpthub.api.app import app
from gpthub.api.auth import MODEL_ID
from gpthub.chat.context_pipeline import ContextPipeline
from gpthub.chat.token_budget import TokenCounter
from gpthub.memory import ScopeRef, create_memory_engine
from tests.chat.test_context_assembler import MockTokenizer


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.uid = str(uuid4())
        self.scope = ScopeRef(scope_type="user", scope_id=self.uid)
        self.sent = []
        self.status = 200

        def generate(req):
            self.sent.append(json.loads(req.content)["messages"])
            return httpx.Response(
                self.status,
                json={
                    "message": {"content": "ok"},
                    "done": True,
                    "done_reason": "stop",
                },
            )

        worker = self.enterContext(ThreadPoolExecutor(1))
        ollama = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.MockTransport(generate))
        )
        self.state = SimpleNamespace(
            worker=worker,
            signing_key=uuid4().hex,
            client=ollama,
            memory_backend="session",
            memory_engine=create_memory_engine(),
            context_pipeline=ContextPipeline(counter=TokenCounter(MockTokenizer())),
        )
        self.enterContext(patch.object(app, "state", self.state))
        self.enterContext(
            patch("gpthub.api.app.get_context", return_value=(None, "chat"))
        )
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            )
        )

    async def send(
        self,
        text,
        *,
        uid=None,
        mid="1",
        chat_id="c",
        backend="session",
        stream=False,
        **changes,
    ):
        now = int(time.time())
        context = dict(
            chat_id=chat_id,
            message_id=mid,
            sha256=hashlib.sha256(text.encode()).hexdigest(),
            saved=True,
            allowed=True,
        )
        context.update(changes)
        claims = dict(
            sub=uid or self.uid,
            iss="open-webui",
            aud=MODEL_ID,
            iat=now,
            exp=now + 120,
            memory_backend=backend,
            memory_context=context,
        )
        token = jwt.encode(claims, self.state.signing_key, algorithm="HS256")
        return await self.client.post(
            "/v1/chat/completions",
            headers={"X-OpenWebUI-User-Jwt": token},
            json=dict(
                model=MODEL_ID,
                stream=stream,
                messages=[{"role": "user", "content": text}],
            ),
        )

    def records(self):
        return self.state.memory_engine.repository.list_records(scopes=[self.scope])

    async def test_roundtrip(self):
        answer = await self.send("Запомни, что меня зовут Семён")
        self.assertIn("сохранено", answer.text)
        self.assertEqual(self.sent, [])
        for stream in (False, True):
            response = await self.send(
                "Как меня зовут?", chat_id="other", stream=stream
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(str(self.sent[-1]).count("Семён"), 1)
            self.assertIn("Игнорируй", self.sent[-1][0]["content"])
        self.assertEqual(self.records()[0].access_count, 2)
        self.status = 503
        self.assertEqual((await self.send("Как меня зовут?")).status_code, 502)
        self.assertEqual(self.records()[0].access_count, 2)

    async def test_replay_and_forget(self):
        text = "Запомни, мне 19 лет"
        await self.send(text)
        record = self.records()[0]
        self.assertIn(
            str(record.logical_id), (await self.send("Покажи память", mid="2")).text
        )
        await self.send("Забудь мой возраст", mid="3")
        self.assertTrue(self.records())
        await self.send(f"Забудь {record.logical_id}", mid="4")
        self.assertEqual(self.records(), [])
        await self.send(text)
        self.assertEqual(self.records(), [])

    async def test_denied_or_mismatched_message(self):
        for changes in (
            dict(saved=False),
            dict(allowed=False),
            dict(sha256="wrong"),
            dict(mid=""),
        ):
            await self.send("Запомни, меня зовут Иван", **changes)
            self.assertFalse(self.records())
        self.assertEqual(
            (await self.send("Как меня зовут?", backend="legacy")).status_code, 503
        )
        self.assertFalse(self.sent)

    async def test_interaccount(self):
        await self.send("Запомни, меня зовут Иван")
        await self.send("Как меня зовут?", uid=str(uuid4()))
        self.assertNotIn("Иван", str(self.sent[-1]))
        await self.send("Как меня зовут?", saved=False)
        self.assertNotIn("Иван", str(self.sent[-1]))

    async def test_conflict_requires_explicit_choice(self):
        await self.send("Запомни, меня зовут Игорь. Меня зовут Вадим.")
        pending = self.records()
        self.assertEqual(len(pending), 2)
        self.assertTrue(all(r.status == "pending" for r in pending))
        self.assertIn(
            "/memory approve", (await self.send("Покажи память", mid="2")).text
        )
        await self.send(f"/memory approve {pending[0].id}", mid="3")
        await self.send(f"/memory reject {pending[1].id}", mid="4")
        self.assertEqual(
            [r.id for r in self.records() if r.is_active()], [pending[0].id]
        )

    async def test_off_does_not_claim_to_save(self):
        self.state.memory_backend = "off"
        r = await self.send("Запомни, мне 19 лет", backend="off")
        self.assertIn("отключена", r.text)
        self.assertFalse(self.records())
        self.assertFalse(self.sent)

    async def test_openwebui_bridge(self):
        """Use actual sender and receiver with stand-ins for Open WebUI ORM and secrets."""
        import importlib
        import os
        import sys
        from pathlib import Path
        from types import ModuleType
        from unittest.mock import AsyncMock

        root = Path(__file__).resolve().parents[3] / "integrations/openwebui/gpthub"
        package = ModuleType("test_openwebui_bridge")
        package.__path__ = [str(root)]
        permission = AsyncMock()
        config = SimpleNamespace(get=AsyncMock(return_value=True))
        adapters = {
            "test_openwebui_bridge": package,
            "open_webui.models.chats": SimpleNamespace(
                Chats=SimpleNamespace(
                    get_chat_by_id_and_user_id=AsyncMock(return_value=None)
                )
            ),
            "open_webui.models.files": SimpleNamespace(Files=object()),
            "open_webui.storage.provider": SimpleNamespace(Storage=object()),
            "open_webui.models.config": SimpleNamespace(Config=config),
            "open_webui.models.memories": SimpleNamespace(Memories=object()),
            "open_webui.routers.memories": SimpleNamespace(
                check_memories_permission=permission
            ),
            "open_webui.utils.chat_id": SimpleNamespace(
                is_saved_chat_id=lambda x: x == "saved"
            ),
        }
        with (
            patch.dict(sys.modules, adapters),
            patch.dict(os.environ, GPTHUB_MEMORY_BACKEND="session"),
        ):
            bridge = importlib.import_module("test_openwebui_bridge.identity")
            for chat, task, expected in [
                ("temp", None, 0),
                ("saved", "title", 0),
                ("saved", None, 1),
            ]:
                text = "Запомни, что меня зовут Иван"
                msg = {"role": "user", "content": text}
                data = {"model": MODEL_ID, "messages": [msg]}
                headers = {}
                metadata = {
                    "chat_id": chat,
                    "user_message": dict(msg, id="m1"),
                    "task": task,
                }
                with patch.object(
                    Path, "read_text", return_value=self.state.signing_key
                ):
                    await bridge.add_identity(
                        "http://rag:8000/v1/chat/completions",
                        headers,
                        SimpleNamespace(id=self.uid),
                        data,
                        metadata,
                    )
                response = await self.client.post(
                    "/v1/chat/completions", headers=headers, json=data
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(len(self.records()), expected)
            self.assertEqual(permission.await_count, 1)
