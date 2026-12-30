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

from src.chat_context import chat_only
from src.chat_messages import Message, text_messages
from src.generator import OllamaGenerator
from src.request_log import RAGLog
from src.user_indexes import UserIndexes
from src.web_tools import available_tools, openai_calls


MODEL_ID = "gpthub-rag"
MAX_WEB_CALLS = 5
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
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None
    rag_attachments: list[dict[str, str]] = []


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "gpthub"}
    ]}


def completion(data, content, *, stream, done, calls=(), called=False):
    field = "delta" if stream else "message"
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
        if not content:
            message["content"] = None
    finish = "tool_calls" if calls or called else "stop"
    return {
        **data,
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "choices": [{"index": 0, field: message, "finish_reason": finish if done else None}],
    }


def sse(data):
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def status(description, *, done=False):
    event = {
        "type": "status",
        "data": {"action": "rag_progress", "description": description, "done": done},
    }
    return sse({"event": event})


def initial_stage(query, attachments):
    if query.startswith("### Task:"):
        return None
    if attachments:
        return "Обрабатываю вложения…"
    return "Анализирую запрос…" if chat_only(query) else "Проверяю документы…"


def generation_stage(payload, request_log):
    last_message = payload["messages"][-1]
    if last_message.get("tool_name") == "fetch_url":
        return "Анализирую страницу…"
    if last_message.get("tool_name") == "search_web":
        return "Анализирую результаты поиска…"
    return "Анализирую документы…" if request_log.context_tokens else "Думаю…"


async def send_to_ollama(client, payload):
    upstream = client.build_request("POST", f"{generator.base_url}/api/chat", json=payload)
    response = await client.send(upstream, stream=payload["stream"])
    if response.is_error:
        await response.aclose()
        raise HTTPException(502, f"Ollama вернул HTTP {response.status_code}")
    return response


async def events(client, prepare, data, request_log, tools, *, initial_status):
    reason = "cancelled"
    response = None
    call_count = 0
    writing = False
    try:
        if initial_status:
            yield status(initial_status)
        payload = await prepare()
        if initial_status:
            yield status(generation_stage(payload, request_log))
        response = await send_to_ollama(client, payload)
        async for line in response.aiter_lines():
            if not line:
                continue
            item = json.loads(line)
            if "error" in item:
                raise RuntimeError("Ошибка генерации Ollama")
            message = item["message"]
            calls = openai_calls(message.get("tool_calls", []), tools, stream=True, offset=call_count)
            call_count += len(calls)
            content = message.get("content", "")
            if initial_status and calls:
                for call in calls:
                    name = call["function"]["name"]
                    yield status("Ищу в интернете…" if name == "search_web" else "Читаю страницу…")
            elif initial_status and content and not writing and not call_count:
                writing = True
                yield status("Пишу ответ…")
            chunk = completion(data, content, stream=True, done=item["done"],
                               calls=calls, called=bool(call_count))
            if item["done"]:
                reason = "tool_calls" if call_count else item.get("done_reason") or "unknown"
                if initial_status and not call_count:
                    yield status("Готово", done=True)
                yield sse(chunk)
                break
            yield sse(chunk)
        else:
            raise RuntimeError("Ollama завершил поток без последнего сообщения")
    except Exception as error:
        reason = "error"
        if isinstance(error, HTTPException):
            detail = error.detail
        elif isinstance(error, httpx.RequestError):
            detail = "Ollama недоступен. Проверьте OLLAMA_BASE_URL."
        else:
            detail = "Не удалось получить ответ от Ollama"
        if initial_status:
            yield status("Не удалось завершить ответ", done=True)
        yield sse({"error": {"message": detail}})
    finally:
        request_log.finish(reason)
        if response is not None:
            await response.aclose()
    yield "data: [DONE]\n\n"


async def confirmation_events(chunk):
    yield sse(chunk)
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
    tools = available_tools(body.tools or ())
    web_history = [] if tools else None
    try:
        query, history = text_messages(body.messages, web_history=web_history)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    call_count = sum(len(msg.get("tool_calls", ())) for msg in web_history or ())
    if body.tool_choice == "none" or call_count >= MAX_WEB_CALLS:
        tools = {}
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

    async def prepare():
        context, mode = await get_context(
            state, user_id, body.rag_attachments, query, history, request_log,
        )
        payload = generator.payload(
            query, context, history=history, mode=mode,
            tools=tools.values(), web_history=web_history or (),
        )
        payload["stream"] = body.stream
        request_log.start_generation(mode)
        return payload

    if body.stream:
        initial_status = initial_stage(query, body.rag_attachments)
        return StreamingResponse(
            events(state.client, prepare, data, request_log, tools, initial_status=initial_status),
            media_type="text/event-stream",
        )
    try:
        response = await send_to_ollama(state.client, await prepare())
        result = response.json()
        message = result["message"]
        calls = openai_calls(message.get("tool_calls", []), tools, stream=False)
        answer = completion(data, message.get("content", ""), stream=False, done=True, calls=calls)
    except (ValueError, KeyError, TypeError) as error:
        request_log.finish("error")
        raise HTTPException(502, "Некорректный ответ Ollama") from error
    except httpx.RequestError as error:
        request_log.finish("error")
        raise HTTPException(502, "Ollama недоступен. Проверьте OLLAMA_BASE_URL.") from error
    except asyncio.CancelledError:
        request_log.finish("cancelled")
        raise
    except Exception:
        request_log.finish("error")
        raise
    request_log.finish("tool_calls" if calls else result.get("done_reason") or "unknown")
    return answer
