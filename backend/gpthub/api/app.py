"""Входящие запросы Open WebUI и управление одним ходом чата GPTHUB."""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from functools import partial
from pathlib import Path
from uuid import UUID

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from gpthub.api.auth import MODEL_ID, verified_user
from gpthub.api.memory import REVIEW_COMMAND, MemoryTurn, prepare_memory
from gpthub.api.responses import completion, confirmation_events, events, parse_response
from gpthub.chat.context_assembler import ContextOverflowError
from gpthub.chat.context_pipeline import ContextPipeline
from gpthub.chat.messages import Message, parse_messages
from gpthub.chat.retrieval_policy import chat_only
from gpthub.chat.token_budget import TokenBudgetConfig
from gpthub.chat.user_indexes import UserIndexes
from gpthub.llm.ollama import OllamaGenerator
from gpthub.memory import create_memory_engine
from gpthub.memory.enums import MemoryIntent
from gpthub.memory.router import MemoryRouter
from gpthub.observability.request_log import RequestLog

logger = logging.getLogger(__name__)

generator = OllamaGenerator(
    model=os.getenv("OLLAMA_MODEL", "qwen4:35b-a3b-q4_K_M"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)


async def cleanup_loop(app, interval):
    while True:
        try:
            await asyncio.get_running_loop().run_in_executor(
                app.state.worker,
                app.state.indexes.cleanup,
            )
        except Exception:
            logger.exception("RAG cleanup skipped, retrying on next pass")
        await asyncio.sleep(interval)


@asynccontextmanager
async def lifespan(app):
    backend = os.getenv("GPTHUB_MEMORY_BACKEND", "legacy")
    if backend not in {"legacy", "session", "off"}:
        raise RuntimeError("Invalid GPTHUB_MEMORY_BACKEND")
    app.state.memory_backend = backend
    app.state.memory_engine = create_memory_engine() if backend == "session" else None
    app.state.signing_key = Path("/run/secrets/rag_jwt").read_text().strip()
    if len(app.state.signing_key) < 32:
        raise RuntimeError("Missing or short signing key")
    interval = int(os.getenv("RAG_CLEANUP_INTERVAL_SECONDS", "3600"))
    if interval <= 0:
        raise ValueError("RAG_CLEANUP_INTERVAL_SECONDS must be positive")
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as worker:
        app.state.worker = worker
        # Проверяем настройки и загружаем токенизатор до создания фонового индексатора.
        config = TokenBudgetConfig.from_env()
        app.state.context_pipeline = await loop.run_in_executor(
            worker, partial(ContextPipeline, config=config)
        )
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
    return {
        "object": "list",
        "data": [
            {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "gpthub"}
        ],
    }


async def get_context(
    state,
    user_id,
    attachments,
    query,
    history,
    request_log,
):
    """Получить структурированные фрагменты только из разрешённой области поиска."""

    if not attachments and chat_only(query):
        request_log.record_decision("chat", "chat_only")
        return None, "chat"

    request_log.record_decision("chat", "preparing_index")

    loop = asyncio.get_running_loop()

    if any(
        not all(file.get(k) for k in ("id", "name", "data")) for file in attachments
    ):
        raise HTTPException(
            422,
            "Вложение должно содержать id, name и data",
        )

    try:
        jobs = await loop.run_in_executor(
            state.worker,
            state.indexes.schedule,
            user_id,
            attachments,
        )

        indexed = await asyncio.gather(
            *(asyncio.shield(asyncio.wrap_future(job)) for job in jobs)
        )

    except ValueError as error:
        if not attachments:
            raise

        raise HTTPException(
            422,
            "Не удалось прочитать вложение",
        ) from error

    if len(indexed) != len(attachments) or any(
        not item.document_id for item in indexed
    ):
        raise HTTPException(
            503,
            "Индекс вложений пока недоступен",
        )

    request_log.record_decision("chat", "search_started")

    search = partial(
        state.indexes.search,
        user_id,
        query,
        history,
        [item.document_id for item in indexed],
        request_log,
        structured=True,
    )

    return await loop.run_in_executor(
        state.worker,
        search,
    )


@app.post("/v1/chat/completions")
async def chat(
    body: Chat,
    request: Request,
    client_response: Response,
    user_id: UUID = Depends(verified_user),
):
    if body.model != MODEL_ID:
        raise HTTPException(404, "Неизвестная модель")
    try:
        turn = parse_messages(body.messages)
        query = turn.query
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    state = request.app.state
    backend = getattr(state, "memory_backend", "legacy")
    if backend != getattr(request.state, "memory_backend", "legacy"):
        raise HTTPException(503, "Несогласованная конфигурация памяти.")
    memory = MemoryTurn()
    confirmation = request.state.memory_confirmation if backend == "legacy" else None
    if not confirmation and body.rag_attachments:
        digest = hashlib.sha256(
            json.dumps(
                body.rag_attachments, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        expected = request.state.attachments_sha256
        if (
            not isinstance(expected, str)
            or not expected.isascii()
            or not hmac.compare_digest(digest, expected)
        ):
            raise HTTPException(401, "Вложение не подтверждено Open WebUI")
        if not query:
            query = "Кратко опиши содержание приложенного документа, его тему и основные выводы."
    elif not confirmation and not query:
        raise HTTPException(400, "Нужен текстовый вопрос")
    if backend == "off" and (
        REVIEW_COMMAND.fullmatch(turn.query)
        or MemoryRouter().route(turn.query).intent
        in {
            MemoryIntent.REMEMBER,
            MemoryIntent.CORRECT,
            MemoryIntent.INSPECT,
            MemoryIntent.FORGET,
        }
    ):
        confirmation = "Память GPTHUB отключена."
    if backend == "session" and turn.query:
        engine = state.memory_engine
        command = REVIEW_COMMAND.fullmatch(turn.query) or engine.router.route(
            turn.query
        ).intent in {
            MemoryIntent.REMEMBER,
            MemoryIntent.CORRECT,
            MemoryIntent.INSPECT,
            MemoryIntent.FORGET,
        }
        try:
            memory = await asyncio.to_thread(
                prepare_memory,
                engine,
                user_id,
                getattr(request.state, "memory_context", None),
                turn.query,
            )
        except Exception as error:
            if command:
                raise HTTPException(503, "Память сеанса недоступна.") from error
            logger.warning("Memory unavailable (%s)", type(error).__name__)
        confirmation = memory.answer
        if command and confirmation is None:
            confirmation = "Память недоступна для этого сообщения. Изменений нет."
    request_log = RequestLog(query, user_id=user_id)
    headers = {"X-Request-ID": request_log.request_id}
    client_response.headers.update(headers)
    data = {
        "id": f"chatcmpl-{request_log.request_id}",
        "created": int(time.time()),
        "model": MODEL_ID,
    }
    if confirmation:
        answer = completion(data, confirmation, stream=body.stream, done=True)
        request_log.record_decision("memory_confirmation", "memory_confirmation")
        request_log.finish("stop")
        if body.stream:
            return StreamingResponse(
                confirmation_events(answer),
                media_type="text/event-stream",
                headers=headers,
            )
        return answer
    try:
        rag_result, mode = await get_context(
            state,
            user_id,
            body.rag_attachments,
            query,
            turn.history,
            request_log,
        )

        system_prompt = generator.system_prompt(
            has_context=rag_result is not None,
            mode=mode,
            has_turn_data=bool(
                (memory.result and memory.result.hits)
                or turn.memory
                or turn.current_tool_results
                or turn.assistant_steps
            ),
        )

        trace = request_log.create_context_trace()

        prepare = partial(
            state.context_pipeline.prepare,
            query=query,
            turn=turn,
            rag_result=rag_result,
            system_prompt=system_prompt,
            trace=trace,
            memory_result=memory.result,
            include_legacy_profile=backend == "legacy",
        )

        try:
            prepared = await asyncio.get_running_loop().run_in_executor(
                state.worker,
                prepare,
            )

        except ContextOverflowError as error:
            raise HTTPException(
                413,
                "Обязательные данные запроса превышают контекстное окно модели.",
            ) from error

        request_log.record_context(prepared.assembly, label_map=prepared.label_map)
        if rag_result is not None and not prepared.references:
            # Поиск дал фрагменты, но ни один не попал в итоговый запрос.
            mode = "context_excluded"
            request_log.record_decision(mode, "no_selected_fragments")

        payload = generator.prepared_payload(
            messages=prepared.assembly.messages,
            config=state.context_pipeline.config,
            think=False,
            stream=body.stream,
        )

        upstream = state.client.build_request(
            "POST", f"{generator.base_url}/api/chat", json=payload
        )
        request_log.start_generation(mode)
        try:
            response = await state.client.send(upstream, stream=body.stream)
        except httpx.RequestError as error:
            raise HTTPException(
                502, "Ollama недоступен. Проверьте OLLAMA_BASE_URL."
            ) from error
        if not response.is_success:
            await response.aclose()
            raise HTTPException(502, f"Ollama вернул HTTP {response.status_code}")
        # Учитываем только тот контекст, который попал в запрос с успешным HTTP-ответом.
        request_log.mark_accepted(
            with_context=bool(prepared.references),
            original_labels=prepared.original_labels,
            sent_context_tokens=(prepared.assembly.source_usage["rag"]),
        )
        if memory.access and prepared.selected_memory_ids:
            try:
                await asyncio.to_thread(
                    state.memory_engine.mark_used,
                    prepared.selected_memory_ids,
                    memory.access,
                )
            except Exception as error:
                logger.warning("Memory accounting failed (%s)", type(error).__name__)
        if body.stream:
            return StreamingResponse(
                events(response, data, request_log),
                media_type="text/event-stream",
                headers=headers,
            )
        try:
            result = response.json()
            content, _, reason = parse_response(result, stream=False)
            request_log.record_usage(result)
        except ValueError as error:
            raise HTTPException(502, "Некорректный ответ Ollama") from error
        finally:
            await response.aclose()
        answer = completion(
            data, content, stream=False, done=True, finish_reason=reason
        )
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
