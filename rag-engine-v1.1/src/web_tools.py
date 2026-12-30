"""Translate Open WebUI's web tools to Ollama and back. Open WebUI executes them."""
import json
from urllib.parse import urlsplit
from uuid import uuid4


WEB_TOOLS = {"search_web": "query", "fetch_url": "url"}


def available_tools(tools):
    return {
        tool["function"]["name"]: tool
        for tool in tools
        if tool.get("type") == "function"
        and isinstance(tool.get("function"), dict)
        and isinstance(tool["function"].get("name"), str)
        and tool["function"]["name"] in WEB_TOOLS
    }


def arguments(function):
    name = function.get("name")
    args = function.get("arguments")
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(name, str) or name not in WEB_TOOLS or not isinstance(args, dict):
        raise ValueError("Неизвестный веб-инструмент")
    key = WEB_TOOLS[name]
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Пустой аргумент веб-инструмента")
    value = value.strip()
    if name == "fetch_url":
        url = urlsplit(value)
        if url.scheme not in ("http", "https") or not url.hostname or url.username is not None:
            raise ValueError("Нужен публичный HTTP(S) URL")
    result = {key: value}
    if name == "search_web" and type(args.get("count")) is int:
        result["count"] = args["count"]
    return result


def openai_calls(calls, tools, *, stream, offset=0):
    converted = []
    for call in calls:
        function = call["function"]
        name = function["name"]
        if name not in tools:
            raise ValueError("Инструмент не разрешён в этом чате")
        entry = {
            "id": call.get("id") or f"call_{uuid4().hex}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments(function), ensure_ascii=False),
            },
        }
        if stream:
            entry["index"] = offset + len(converted)
        converted.append(entry)
    return converted
