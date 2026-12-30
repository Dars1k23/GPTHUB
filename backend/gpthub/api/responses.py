"""Ответы чата в форматах JSON и SSE с единой проверкой данных Ollama."""

import json

import httpx


class ProviderResponseError(ValueError):
    """Провайдер прислал ошибку, неполный ответ или неверную структуру."""


def parse_response(item, *, stream):
    """Возвращает текст, признак финала и причину завершения."""
    if not isinstance(item, dict) or "error" in item:
        raise ProviderResponseError("Ошибка провайдера")
    done = item.get("done")
    if type(done) is not bool or (not stream and not done):
        raise ProviderResponseError("Некорректный признак завершения")
    message = item.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ProviderResponseError("В ответе отсутствует текст")
    if not done:
        return message["content"], False, None

    # Обычный текстовый ответ завершается штатно или по лимиту токенов.
    reason = item.get("done_reason") or "stop"
    if reason not in ("stop", "length"):
        raise ProviderResponseError("Неизвестная причина завершения")
    return message["content"], True, reason


def completion(data, content, *, stream, done, finish_reason="stop"):
    """Для промежуточного фрагмента причина завершения всегда равна null."""
    field = "delta" if stream else "message"
    message = {"role": "assistant", "content": content}
    return {
        **data,
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "choices": [{
            "index": 0,
            field: message,
            "finish_reason": finish_reason if done else None,
        }],
    }


def _event(item):
    return f"data: {json.dumps(item, ensure_ascii=False)}\n\n"


async def events(response, data, request_log):
    """Преобразуем NDJSON в SSE и закрываем соединение при любом исходе."""
    reason = "cancelled"
    try:
        async for line in response.aiter_lines():
            if not line.strip():
                continue
            result = json.loads(line)
            content, done, finish = parse_response(result, stream=True)
            chunk = completion(data, content, stream=True, done=done, finish_reason=finish)
            if done:
                request_log.record_usage(result)
                reason = finish
                break
            yield _event(chunk)
        else:
            raise ProviderResponseError("Поток оборвался до финального сообщения")
    except (ProviderResponseError, json.JSONDecodeError, UnicodeError, httpx.HTTPError):
        # Заголовки уже отправлены. Ошибку передаём отдельным событием
        # без текста провайдера и без ложного успешного финала.
        reason = "error"
        yield _event({"error": {
            "message": "Не удалось получить полный ответ Ollama.",
            "type": "upstream_error",
        }})
        return
    except Exception:
        reason = "error"
        raise
    finally:
        try:
            await response.aclose()
        finally:
            request_log.finish(reason)
    yield _event(chunk)
    yield "data: [DONE]\n\n"


async def confirmation_events(chunk):
    yield _event(chunk)
    yield "data: [DONE]\n\n"
