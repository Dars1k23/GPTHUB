"""Check the URL before Open WebUI fetches the page."""
from urllib.parse import urlsplit


NAME = "fetch_url"


def arguments(args):
    value = args.get("url")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Пустой аргумент веб-инструмента")
    value = value.strip()
    url = urlsplit(value)
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None:
        raise ValueError("Нужен публичный HTTP(S) URL")
    return {"url": value}
