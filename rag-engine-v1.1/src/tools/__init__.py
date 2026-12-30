"""Translate Open WebUI tool calls to Ollama and back. Open WebUI executes them."""
import json
from uuid import uuid4

from . import fetch_url, render_visualization, search_web, skills


WEB_TOOLS = {search_web.NAME, fetch_url.NAME}
VISUALIZATION = render_visualization.NAME
SUPPORTED_TOOLS = {
    search_web.NAME: search_web.arguments,
    fetch_url.NAME: fetch_url.arguments,
    VISUALIZATION: render_visualization.arguments,
    skills.NAME: skills.arguments,
}


def available_tools(tools):
    return {
        tool["function"]["name"]: tool
        for tool in tools
        if tool.get("type") == "function"
        and isinstance(tool.get("function"), dict)
        and isinstance(tool["function"].get("name"), str)
        and tool["function"]["name"] in SUPPORTED_TOOLS
    }


def arguments(function):
    name = function.get("name")
    args = function.get("arguments")
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(name, str) or name not in SUPPORTED_TOOLS or not isinstance(args, dict):
        raise ValueError("Неизвестный инструмент")
    return SUPPORTED_TOOLS[name](args)


def openai_calls(calls, tools, *, stream, offset=0):
    converted = []
    for call in calls:
        function = call["function"]
        name = function["name"]
        if name not in tools:
            raise ValueError("Инструмент не разрешён в этом чате")
        args = arguments(function)
        if name == skills.NAME:
            allowed = tools[name]["function"]["parameters"]["properties"]["id"]["enum"]
            if args["id"] not in allowed:
                raise ValueError("Скилл недоступен для этого запроса")
        entry = {
            "id": call.get("id") or f"call_{uuid4().hex}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }
        if stream:
            entry["index"] = offset + len(converted)
        converted.append(entry)
    return converted
