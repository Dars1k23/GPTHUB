"""Prepare a search request for Open WebUI."""

NAME = "search_web"


def arguments(args):
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Пустой аргумент веб-инструмента")
    result = {"query": query.strip()}
    if type(args.get("count")) is int:
        result["count"] = args["count"]
    return result
