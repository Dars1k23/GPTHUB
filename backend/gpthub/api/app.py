"""Входящие запросы Open WebUI и управление одним ходом чата GPTHUB."""
import asyncio
import hashlib
import hmac
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
import logging
from pathlib import Path
from uuid import UUID

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from gpthub.api.auth import MODEL_ID, verified_user
from gpthub.api.responses import completion, confirmation_events, events, parse_response
from gpthub.llm.ollama import OllamaGenerator
from gpthub.chat.messages import Message, parse_messages
from gpthub.chat.retrieval_policy import chat_only
from gpthub.observability.request_log import RequestLog
from gpthub.chat.user_indexes import UserIndexes


generator = OllamaGenerator(
    model=os.getenv("OLLAMA_MODEL", "qwen4:35b-a3b-q4_K_M"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)


async def cleanup_loop(app, interval):
    while True:
        try:
            await asyncio.get_running_loop().run_in_executor(
                app.state.worker, app.state.indexes.cleanup,
            )
        except Exception:
            logging.exception("RAG cleanup skipped, retrying on next pass")
        await asyncio.sleep(interval)


@asynccontextmanager
async def lifespan(app):
    app.state.signing_key = Path("/run/secrets/rag_jwt").read_text().strip()
    if len(app.state.signing_key) < 32:
        raise RuntimeError("Missing or short signing key")
    interval = int(os.getenv("RAG_CLEANUP_INTERVAL_SECONDS", "3600"))
    if interval <= 0:
        raise ValueError("RAG_CLEANUP_INTERVAL_SECONDS must be positive")
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as worker:
        app.state.worker = worker
        app.state.indexes = await loop.run_in_executor(worker, UserIndexes)
        task = asyncio.create_task(cleanup_loop(app, interval))
        try:
            async with httpx.AsyncClient(timeout=600) as client:
                app.state.client = client
                yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await loop.run_in_executor(worker, app.state.indexes.close)


app = FastAPI(lifespan=lifespan)


class Chat(BaseModel):
    model: str
    messages: list[Message]
    stream: bool = False
    rag_attachments: list[dict[str, str]] = Field(default_factory=list)


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "gpthub"}
    ]}


async def get_context(state, user_id, attachments, query, history, request_log):
    """Поиск получает только реплики предыдущих ходов."""
    if not attachments and chat_only(query):
        request_log.record_decision("chat", "chat_only")
        return "", "chat"

    request_log.record_decision("chat", "preparing_index")
    loop = asyncio.get_running_loop()
    if any(not all(file.get(k) for k in ("id", "name", "data")) for file in attachments):
        raise HTTPException(422, "Вложение должно содержать id, name и data")

    try:
        jobs = await loop.run_in_executor(
            state.worker, state.indexes.schedule, user_id, attachments,
        )
        # Отмена клиентского запроса не отменяет общую индексацию файла.
        indexed = await asyncio.gather(*(
            asyncio.shield(asyncio.wrap_future(job)) for job in jobs
        ))
    except ValueError as error:
        if not attachments:
            raise
        raise HTTPException(422, "Не удалось прочитать вложение") from error

    # При ошибке индекса нельзя расширять область поиска на все документы.
    if len(indexed) != len(attachments) or any(not item.document_id for item in indexed):
        raise HTTPException(503, "Индекс вложений пока недоступен")
    request_log.record_decision("chat", "search_started")
    return await loop.run_in_executor(
        state.worker, state.indexes.search, user_id, query, history,
        [item.document_id for item in indexed], request_log,
    )


@app.post("/v1/chat/completions")
async def chat(body: Chat, request: Request, client_response: Response, user_id: UUID = Depends(verified_user)):
    if body.model != MODEL_ID:
        raise HTTPException(404, "Неизвестная модель")
    try:
        turn = parse_messages(body.messages)
        query = turn.query
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    state = request.app.state
    confirmation = request.state.memory_confirmation
    if not confirmation and body.rag_attachments:
        digest = hashlib.sha256(json.dumps(
            body.rag_attachments, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        expected = request.state.attachments_sha256
        if not isinstance(expected, str) or not expected.isascii() or not hmac.compare_digest(digest, expected):
            raise HTTPException(401, "Вложение не подтверждено Open WebUI")
        if not query:
            query = "Кратко опиши содержание приложенного документа, его тему и основные выводы."
    elif not confirmation and not query:
        raise HTTPException(400, "Нужен текстовый вопрос")
    request_log = RequestLog(query, user_id=user_id)
    headers = {"X-Request-ID": request_log.request_id}
    client_response.headers.update(headers)
    data = {"id": f"chatcmpl-{request_log.request_id}", "created": int(time.time()), "model": MODEL_ID}
    if confirmation:
        answer = completion(data, confirmation, stream=body.stream, done=True)
        request_log.record_decision("memory_confirmation", "memory_confirmation")
        request_log.finish("stop")
        if body.stream:
            return StreamingResponse(confirmation_events(answer), media_type="text/event-stream", headers=headers)
        return answer
    try:
        context, mode = await get_context(
            state, user_id, body.rag_attachments, query, turn.history, request_log,
        )
        # Профиль и шаги инструментов добавляем только к запросу для генерации.
        payload = generator.payload(
            query, context, history=turn.ordered_history, mode=mode,
            turn_data=turn.generation_data(),
        )
        payload["stream"] = body.stream
        upstream = state.client.build_request("POST", f"{generator.base_url}/api/chat", json=payload)
        request_log.start_generation(mode)
        try:
            response = await state.client.send(upstream, stream=body.stream)
        except httpx.RequestError as error:
            raise HTTPException(502, "Ollama недоступен. Проверьте OLLAMA_BASE_URL.") from error
        if not response.is_success:
            await response.aclose()
            raise HTTPException(502, f"Ollama вернул HTTP {response.status_code}")
        # Учитываем только тот контекст, который попал в запрос с успешным HTTP-ответом.
        request_log.mark_accepted(
            with_context=bool(context) and context in payload["messages"][-1]["content"]
        )
        if body.stream:
            return StreamingResponse(events(response, data, request_log), media_type="text/event-stream", headers=headers)
        try:
            content, _, reason = parse_response(response.json(), stream=False)
        except ValueError as error:
            raise HTTPException(502, "Некорректный ответ Ollama") from error
        finally:
            await response.aclose()
        answer = completion(data, content, stream=False, done=True, finish_reason=reason)
    except asyncio.CancelledError:
        request_log.finish("cancelled")
        raise
    except HTTPException as error:
        error.headers = {**(error.headers or {}), **headers}
        request_log.finish("error")
        raise
    except Exception:
        request_log.finish("error")
        raise
    request_log.finish(reason)
    return answer
