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
from src.tools import VISUALIZATION, available_tools, diagram, openai_calls, render_visualization, skills
from src.vision import MAX_IMAGES, prepare_images


MODEL_ID = "gpthub-rag"
MAX_TOOL_CALLS = 5
TOOL_STATUSES = {
    "search_web": "Ищу в интернете…",
    "fetch_url": "Читаю страницу…",
    VISUALIZATION: "Создаю визуализацию…",
    skills.NAME: "Читаю инструкции скилла…",
}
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
        request.state.skills_sha256 = claims.get("skills_sha256")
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
    rag_skills: list[skills.Skill] = []


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "gpthub"}
    ]}


def completion(data, content, *, stream, done, calls=(), called=False, usage=None):
    field = "delta" if stream else "message"
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
        if not content:
            message["content"] = None
    finish = "tool_calls" if calls or called else "stop"
    result = {
        **data,
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "choices": [{"index": 0, field: message, "finish_reason": finish if done else None}],
    }
    if done and usage:
        result["usage"] = usage
    return result


def sse(data):
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def status(description, *, done=False):
    event = {
        "type": "status",
        "data": {"action": "rag_progress", "description": description, "done": done},
    }
    return sse({"event": event})


def context_status(description, usage):
    if not usage:
        return description
    window = usage.get("context_window")
    remaining = usage.get("context_remaining")
    if type(window) is not int or type(remaining) is not int or not 0 <= remaining <= window:
        return description
    label = f"{remaining:,} из {window:,}".replace(",", "\u202f")
    return f"{description} · Остаток контекста ≈ {label} токенов"


def initial_stage(query, attachments, images=()):
    if query.startswith("### Task:"):
        return None
    if attachments:
        return "Обрабатываю вложения…"
    if images:
        return "Обрабатываю изображения…"
    return "Анализирую запрос…" if chat_only(query) else "Проверяю документы…"


def generation_stage(payload, request_log):
    last_message = payload["messages"][-1]
    if last_message.get("tool_name") == "fetch_url":
        return "Анализирую страницу…"
    if last_message.get("tool_name") == "search_web":
        return "Анализирую результаты поиска…"
    if last_message.get("tool_name") == skills.NAME:
        return "Применяю скилл…"
    if last_message.get("images"):
        return "Анализирую изображение…"
    return "Анализирую документы…" if request_log.context_tokens else "Думаю…"


async def send_to_ollama(client, payload):
    upstream = client.build_request("POST", f"{generator.base_url}/api/chat", json=payload)
    response = await client.send(upstream, stream=payload["stream"])
    if response.is_error:
        detail = f"Ollama вернул HTTP {response.status_code}"
        try:
            if response.status_code == 400:
                await response.aread()
                if b"prompt is longer than the context length" in response.content:
                    detail = "Запрос превышает окно контекста Ollama. Сократите текст или откройте новый чат."
        finally:
            await response.aclose()
        raise HTTPException(502, detail)
    return response


async def diagram_result(client, payload, tools, request_log, *, stream):
    response = await send_to_ollama(client, payload)
    result = response.json()
    request_log.record_usage(result, payload["options"]["num_ctx"])
    if result.get("done_reason") == "length":
        raise HTTPException(502, "Схема слишком большая. Уточните, какую часть нужно показать.")
    try:
        graph = diagram.Diagram.model_validate_json(result["message"]["content"])
        args = diagram.render(graph)
    except (ValueError, KeyError, TypeError) as error:
        raise HTTPException(502, "Не удалось распознать блоки и связи. Попробуйте более чёткий снимок.") from error
    calls = openai_calls([{"function": {"name": VISUALIZATION, "arguments": args}}], tools, stream=stream)
    return graph.summary, calls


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
        if "format" in payload:
            summary, calls = await diagram_result(client, payload, tools, request_log, stream=True)
            reason = "tool_calls"
            async for chunk in visualization_events(data, calls, summary, request_log.usage):
                yield chunk
            return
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
                    yield status(TOOL_STATUSES[name])
            elif initial_status and content and not writing and not call_count:
                writing = True
                yield status("Пишу ответ…")
            if item["done"]:
                request_log.record_usage(item, payload["options"]["num_ctx"])
                reason = "tool_calls" if call_count else item.get("done_reason") or "unknown"
                if initial_status and not call_count:
                    yield status(context_status("Готово", request_log.usage), done=True)
            yield sse(completion(data, content, stream=True, done=item["done"],
                                 calls=calls, called=bool(call_count), usage=request_log.usage))
            if item["done"]:
                break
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


async def confirmation_events(chunk, *, show_status=False, usage=None):
    if show_status:
        yield status(context_status("Готово", usage), done=True)
    yield sse(chunk)
    yield "data: [DONE]\n\n"


async def visualization_events(data, calls, summary="", usage=None):
    yield status(context_status(TOOL_STATUSES[VISUALIZATION], usage))
    yield sse(completion(data, summary, stream=True, done=False, calls=calls))
    yield sse(completion(data, "", stream=True, done=True, called=True, usage=usage))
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


async def select_tools(state, query, catalog, tools, request_log, has_image):
    started = time.perf_counter()
    ranked, draw_diagram = await asyncio.get_running_loop().run_in_executor(
        state.worker, state.indexes.skills.rank, query, catalog, tools, has_image,
    )
    shortlist = [item for item, _ in ranked if isinstance(item, skills.Skill)][:skills.TOP_K]
    selected = {}
    for item, _ in ranked:
        if isinstance(item, str):
            selected[item] = tools[item]
        elif skills.NAME not in selected:
            selected[skills.NAME] = skills.loader(shortlist)
    if ranked:
        best, score = ranked[0]
        name = best if isinstance(best, str) else skills.NAME
        request_log.skill_search = [
            f"skill_candidates={len(ranked)}",
            f"skill_top={name}",
            f"skill_top_score={score:.4f}",
            f"skill_search_ms={round((time.perf_counter() - started) * 1000)}",
        ]
    tools.clear()
    tools.update(selected)
    return draw_diagram


@app.post("/v1/chat/completions")
async def chat(body: Chat, request: Request, user_id: UUID = Depends(verified_user)):
    if body.model != MODEL_ID:
        raise HTTPException(404, "Неизвестная модель")
    tools = available_tools(body.tools or ())
    if body.rag_skills:
        digest = hashlib.sha256(json.dumps(
            [skill.model_dump() for skill in body.rag_skills], sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        if not hmac.compare_digest(digest, request.state.skills_sha256 or ""):
            raise HTTPException(401, "Каталог скиллов не подтверждён Open WebUI")
    else:
        tools.pop(skills.NAME, None)
    tool_history = [] if tools else None
    try:
        query, history = text_messages(body.messages, tool_history=tool_history)
        images = next(msg.image_urls() for msg in reversed(body.messages) if msg.role == "user")
        if len(images) > MAX_IMAGES:
            raise ValueError(f"Прикрепите не больше {MAX_IMAGES} изображений за один раз.")
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    call_count = sum(len(msg.get("tool_calls", ())) for msg in tool_history or ())
    loaded = {
        call["function"]["arguments"]["id"]
        for msg in tool_history or () for call in msg.get("tool_calls", ())
        if call["function"]["name"] == skills.NAME
    }
    if loaded:
        if not loaded <= {skill.id for skill in body.rag_skills}:
            raise HTTPException(403, "Скилл недоступен для этого аккаунта")
    if body.tool_choice == "none" or call_count >= MAX_TOOL_CALLS:
        tools = {}
    elif any(msg.get("tool_name") == VISUALIZATION for msg in tool_history or ()):
        tools.pop(VISUALIZATION, None)
    state = request.app.state
    confirmation = request.state.memory_confirmation
    if images and not query:
        query = "Опиши, что изображено на снимках. Прочитай видимый текст, если он есть."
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

    has_image = bool(images or any(msg.get("images") for msg in history))
    if has_image and tool_history and diagram.rendered(tool_history):
        last = tool_history[-1]
        if last.get("tool_name") == VISUALIZATION and render_visualization.accepted(last["content"]):
            answer = completion(data, "Нажми на блок, чтобы увидеть его связи и описание.",
                                stream=body.stream, done=True)
            request_log.mode = "vision"
            request_log.finish("stop")
            if body.stream:
                # This callback only confirms the render. Reuse the previous step's
                # window for the label without reporting the same tokens twice.
                prior = next((msg.usage for msg in reversed(body.messages)
                              if msg.role == "assistant" and msg.usage), None)
                return StreamingResponse(
                    confirmation_events(answer, show_status=True, usage=prior), media_type="text/event-stream",
                )
            return answer

    if not images and not body.rag_attachments and render_visualization.repeat_requested(query):
        last = tool_history[-1] if tool_history else {}
        if last.get("tool_name") == VISUALIZATION and render_visualization.accepted(last["content"]):
            answer = completion(data, "Показываю ещё раз.", stream=body.stream, done=True)
            request_log.mode = "visualization_replay"
            request_log.finish("stop")
            if body.stream:
                return StreamingResponse(
                    confirmation_events(answer, show_status=True), media_type="text/event-stream",
                )
            return answer

        previous = None
        if VISUALIZATION in tools and not tool_history:
            previous = render_visualization.last_accepted(body.messages)
        if previous:
            calls = openai_calls(
                [{"function": {"name": VISUALIZATION, "arguments": previous}}],
                tools, stream=body.stream,
            )
            request_log.mode = "visualization_replay"
            request_log.finish("tool_calls")
            if body.stream:
                return StreamingResponse(visualization_events(data, calls), media_type="text/event-stream")
            return completion(data, "", stream=False, done=True, calls=calls)

    async def prepare():
        draw_diagram = False
        if tools and not tool_history and not query.startswith("### Task:"):
            draw_diagram = await select_tools(state, query, body.rag_skills, tools, request_log, has_image)
        else:
            tools.pop(skills.NAME, None)
        if (images or draw_diagram) and chat_only(query, body.rag_attachments, has_images=True):
            context, mode = "", "vision"
        else:
            context, mode = await get_context(
                state, user_id, body.rag_attachments, query, history, request_log,
            )
        payload = generator.payload(
            query, context, history=history, mode=mode,
            tools=() if draw_diagram else tools.values(), tool_history=tool_history or (), images=images,
        )
        if has_image:
            try:
                await asyncio.to_thread(prepare_images, payload["messages"])
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
        payload["stream"] = body.stream
        if draw_diagram:
            payload["messages"][0]["content"] += " " + diagram.instructions()
            payload["format"] = diagram.Diagram.model_json_schema()
            payload["options"]["num_predict"] = 4096
            payload["stream"] = False
        request_log.start_generation(mode)
        return payload

    if body.stream:
        initial_status = initial_stage(query, body.rag_attachments, images)
        return StreamingResponse(
            events(state.client, prepare, data, request_log, tools, initial_status=initial_status),
            media_type="text/event-stream",
        )
    try:
        payload = await prepare()
        if "format" in payload:
            summary, calls = await diagram_result(state.client, payload, tools, request_log, stream=False)
            request_log.finish("tool_calls")
            return completion(data, summary, stream=False, done=True, calls=calls, usage=request_log.usage)
        response = await send_to_ollama(state.client, payload)
        result = response.json()
        request_log.record_usage(result, payload["options"]["num_ctx"])
        message = result["message"]
        calls = openai_calls(message.get("tool_calls", []), tools, stream=False)
        answer = completion(data, message.get("content", ""), stream=False, done=True,
                            calls=calls, usage=request_log.usage)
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
