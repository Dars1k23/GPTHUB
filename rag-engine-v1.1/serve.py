"""OpenAI-compatible chat provider for the GPTHUB Docker network."""
import asyncio
import hashlib
import hmac
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextlib import suppress
import logging
from pathlib import Path
from uuid import UUID

import httpx
import jwt
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.generator import OllamaGenerator
from src.chat_messages import Message, text_messages
from src.request_log import RAGLog
from src.user_indexes import UserIndexes


MODEL_ID = "gpthub-rag"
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


def verified_user(request: Request) -> UUID:
    headers = request.headers.getlist("X-OpenWebUI-User-Jwt")
    if len(headers) != 1:
        raise HTTPException(401, "Требуется подтверждённый аккаунт Open WebUI")
    try:
        claims = jwt.decode(
            headers[0], request.app.state.signing_key, algorithms=["HS256"],
            issuer="open-webui", audience=MODEL_ID,
            options={"require": ["sub", "exp", "iat", "aud", "iss"]},
        )
        request.state.attachments_sha256 = claims.get("attachments_sha256")
        request.state.memory_confirmation = claims.get("memory_confirmation")
        return UUID(claims["sub"])
    except (jwt.InvalidTokenError, ValueError, TypeError):
        raise HTTPException(401, "Недействительный токен Open WebUI") from None


class Chat(BaseModel):
    model: str
    messages: list[Message]
    stream: bool = False
    rag_attachments: list[dict[str, str]] = []


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "gpthub"}
    ]}


def completion(data, content, *, stream, done):
    field = "delta" if stream else "message"
    message = {"role": "assistant", "content": content}
    return {
        **data,
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "choices": [{"index": 0, field: message, "finish_reason": "stop" if done else None}],
    }


async def events(response, data, request_log):
    reason = "cancelled"
    try:
        async for line in response.aiter_lines():
            if not line:
                continue
            item = json.loads(line)
            if "error" in item:
                raise RuntimeError(item["error"])
            chunk = completion(data, item["message"]["content"], stream=True, done=item["done"])
            if item["done"]:
                reason = item.get("done_reason") or "unknown"
                break
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        else:
            raise RuntimeError("Ollama завершил поток без последнего сообщения")
    except Exception:
        reason = "error"
        raise
    finally:
        request_log.finish(reason)
        await response.aclose()
    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


async def confirmation_events(chunk):
    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


async def get_context(state, user_id, attachments, query, history, request_log):
    loop = asyncio.get_running_loop()
    try:
        jobs = await loop.run_in_executor(state.worker, state.indexes.schedule, user_id, attachments)
        indexed = await asyncio.gather(*[
            asyncio.shield(asyncio.wrap_future(job)) for job in jobs
        ])
        return await loop.run_in_executor(
            state.worker, state.indexes.search, user_id, query, history,
            [item.document_id for item in indexed], request_log,
        )
    except (ValueError, KeyError) as error:
        raise HTTPException(422, "Не удалось прочитать вложение") from error


@app.post("/v1/chat/completions")
async def chat(body: Chat, request: Request, user_id: UUID = Depends(verified_user)):
    if body.model != MODEL_ID:
        raise HTTPException(404, "Неизвестная модель")
    try:
        query, history = text_messages(body.messages)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    state = request.app.state
    confirmation = request.state.memory_confirmation
    if not confirmation and body.rag_attachments:
        digest = hashlib.sha256(json.dumps(
            body.rag_attachments, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        if not hmac.compare_digest(digest, request.state.attachments_sha256 or ""):
            raise HTTPException(401, "Вложение не подтверждено Open WebUI")
        if not query:
            query = "Кратко опиши содержание приложенного документа, его тему и основные выводы."
    elif not confirmation and not query:
        raise HTTPException(400, "Нужен текстовый вопрос")
    request_log = RAGLog(query)
    data = {"id": f"chatcmpl-{request_log.request_id}", "created": int(time.time()), "model": MODEL_ID}
    if confirmation:
        answer = completion(data, confirmation, stream=body.stream, done=True)
        request_log.mode = "memory_confirmation"
        request_log.finish("stop")
        if body.stream:
            return StreamingResponse(confirmation_events(answer), media_type="text/event-stream")
        return answer
    try:
        context, mode = await get_context(
            state, user_id, body.rag_attachments, query, history, request_log,
        )
        payload = generator.payload(query, context, history=history, mode=mode)
        payload["stream"] = body.stream
        upstream = state.client.build_request("POST", f"{generator.base_url}/api/chat", json=payload)
        request_log.start_generation(mode)
        response = await state.client.send(upstream, stream=body.stream)
        if response.is_error:
            await response.aclose()
            raise HTTPException(502, f"Ollama вернул HTTP {response.status_code}")
        if body.stream:
            return StreamingResponse(events(response, data, request_log), media_type="text/event-stream")
        result = response.json()
        answer = completion(data, result["message"]["content"], stream=False, done=True)
    except httpx.RequestError as error:
        request_log.finish("error")
        raise HTTPException(502, "Ollama недоступен. Проверьте OLLAMA_BASE_URL.") from error
    except asyncio.CancelledError:
        request_log.finish("cancelled")
        raise
    except Exception:
        request_log.finish("error")
        raise
    request_log.finish(result.get("done_reason") or "unknown")
    return answer
