"""Check the visualization fragment before passing it to Open WebUI."""
import json
import re

NAME = "render_visualization"

_VISUAL = r"(?:блок[\s-]?)?схем[ау]|график|диаграмм[ау]|картинк[ау]|визуализаци[яю]"
_REPEAT = re.compile(
    rf"(?:а\s+)?(?:где\s+(?:сам[а]?\s+)?(?:{_VISUAL})|"
    rf"(?:сам[а]?\s+)?(?:{_VISUAL})\s+где|"
    rf"повтори(?:те)?\s+(?:{_VISUAL})|"
    rf"(?:покажи(?:те)?|выведи(?:те)?)\s+(?:(?:ещ[её]\s+раз|снова|заново)\s+(?:{_VISUAL})|"
    rf"(?:{_VISUAL})\s+(?:ещ[её]\s+раз|снова|заново)))[?!.\s]*",
    re.IGNORECASE,
)


def repeat_requested(query):
    return bool(_REPEAT.fullmatch(query.strip()))


def accepted(content):
    try:
        result = json.loads(content)
    except ValueError:
        return False
    return isinstance(result, dict) and result.get("status") == "accepted"


def last_accepted(messages):
    """Reuse only a paired, accepted tool call from the supplied chat history."""
    calls = {}
    previous = None
    for message in messages:
        if message.role == "assistant":
            for call in message.tool_calls:
                function = call.get("function")
                if isinstance(function, dict) and function.get("name") == NAME and call.get("id"):
                    calls[call["id"]] = function.get("arguments")
        elif message.role == "tool" and message.tool_call_id in calls and accepted(message.text()):
            raw = calls[message.tool_call_id]
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(args, dict):
                    previous = arguments(args)
            except ValueError:
                continue
    return previous


def arguments(args):
    title = args.get("title")
    html = args.get("html")
    if not isinstance(title, str) or not 1 <= len(title.strip()) <= 160:
        raise ValueError("Нужен заголовок визуализации до 160 символов")
    if not isinstance(html, str) or not html.strip() or len(html.encode("utf-8")) > 256 * 1024:
        raise ValueError("Нужен HTML-фрагмент до 256 КиБ")
    libraries = args.get("libraries")
    if libraries not in (None, [], ["chartjs"]):
        raise ValueError("Поддерживается только встроенная библиотека Chart.js")
    result = {"title": title.strip(), "html": html}
    if libraries:
        result["libraries"] = libraries
    return result
