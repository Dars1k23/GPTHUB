"""Decide whether a chat turn needs evidence before choosing a retrieval mode."""
import re


_DOCUMENTS = re.compile(
    r"\b(?:документ\w*|заметк\w*|баз[аеуы]\s+знаний|корпус\w*|обсидиан\w*|"
    r"obsidian|knowledge base|documents?|notes|corpus|"
    r"в\s+(?:моих|наших|загруженных)\s+файлах|по\s+(?:моим|нашим)\s+файлам)\b",
    re.IGNORECASE,
)
_SMALL_TALK = re.compile(
    r"^(?:привет(?:ик)?|здравствуй(?:те)?|добрый (?:день|вечер)|доброе утро|"
    r"спасибо|благодарю|пока|как дела|как ты|что ты умеешь|что можешь|"
    r"hi|hello|hey|thanks|thank you|how are you)[\s!?.…]*$",
    re.IGNORECASE,
)
_FOLLOW_UP = re.compile(
    r"^(?:а\s+|и\s+|тогда\s+|and\s+)|\b(?:он[аи]?|его|её|ее|их|там|это|этот|"
    r"этого|этой|этих|такой|this|that|it|they)\b",
    re.IGNORECASE,
)
_VISUALIZATION = re.compile(
    r"\b(?:вызови(?:те)?|используй(?:те)?|call|use)\s+(?:инструмент\s+)?"
    r"`?render_visualization\b",
    re.IGNORECASE,
)


def chat_only(query, document_ids=None, *, has_images=False):
    query = query.strip()
    if _SMALL_TALK.fullmatch(query) or query.startswith("### Task:"):
        return True
    return bool((has_images or _VISUALIZATION.search(query)) and not document_ids and not _DOCUMENTS.search(query))


def chat_context(engine, query, history, document_ids=None, *, log=None):
    """Return a context and the source of the routing decision for one turn."""
    query = query.strip()
    if chat_only(query, document_ids):
        return "", "chat"

    explicit = bool(document_ids or _DOCUMENTS.search(query))
    if not engine.documents:
        return "", "empty_index" if explicit else "chat"

    # A short follow-up can refer to an entity named only in the preceding turn.
    if (not document_ids and len(history) >= 2 and history[-1]["role"] == "assistant"
            and history[-2]["role"] == "user" and _FOLLOW_UP.search(query)
            and re.search(r"\[S\d+\]", history[-1]["content"])):
        query = f"{history[-2]['content']}\n{query}"
        explicit = True

    top_k = 10
    if document_ids:
        result = engine.search(query, top_k=top_k, document_id=document_ids)
    else:
        result = engine.search(query, top_k=top_k)
    if log is not None:
        log.record_search(result, top_k)
    if not result.context or not result.reranked:
        return "", "no_match" if explicit else "chat"

    # Cosine scores and BM25 weights are on different scales.
    if not explicit and result.retrieval_mode == "dense" and result.reranked[0].retrieval_score < 0.4:
        return "", "chat"
    return result.context, result.retrieval_mode
