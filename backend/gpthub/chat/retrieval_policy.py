"""Политика обращения к поисковому движку RAG.

Определяет необходимость поиска по документам, обрабатывает
уточняющие вопросы и оценивает релевантность результатов.
"""

import re
from dataclasses import dataclass


# Конфигурация


@dataclass(frozen=True)
class RetrievalPolicyConfig:
    """Настройки политики поиска."""

    top_k: int = 10
    # Минимальная релевантность для неявного Dense-поиска.
    dense_threshold: float = 0.4
    # Пороги BM25 и Hybrid требуют отдельной калибровки.
    # None означает, что фильтрация по оценке отключена.
    bm25_threshold: float | None = None
    hybrid_threshold: float | None = None

    # Использовать предыдущий вопрос при уточнении.
    follow_up_enabled: bool = True

    # Разрешать поиск без явного обращения к документам.
    implicit_search_enabled: bool = True

    def __post_init__(self):
        if self.top_k <= 0:
            raise ValueError("top_k должен быть положительным")

        if not -1.0 <= self.dense_threshold <= 1.0:
            raise ValueError("Некорректный порог Dense")


DEFAULT_CONFIG = RetrievalPolicyConfig()

# Регулярные выражения


# Явное обращение к документам или базе знаний.
_DOCUMENTS = re.compile(
    r"\b(?:"
    r"документ\w*|заметк\w*|"
    r"баз[аеуы]\s+знаний|корпус\w*|"
    r"обсидиан\w*|obsidian|"
    r"knowledge base|documents?|notes|corpus|"
    r"в\s+(?:моих|наших|загруженных)\s+файлах|"
    r"по\s+(?:моим|нашим)\s+файлам|"
    r"в\s+(?:прикрепл[её]нных|добавленных)\s+файлах|"
    r"в\s+(?:этом|данном)\s+файле|"
    r"согласно\s+документ\w*"
    r")\b",
    re.IGNORECASE,
)

# Простые разговорные сообщения, не требующие поиска.
_SMALL_TALK = re.compile(
    r"^(?:"
    r"привет(?:ик)?|здравствуй(?:те)?|"
    r"добрый (?:день|вечер)|доброе утро|"
    r"спасибо(?: большое)?|благодарю|"
    r"пока|до свидания|"
    r"как дела|как ты|"
    r"что ты умеешь|что можешь|"
    r"понятно|ясно|хорошо|"
    r"hi|hello|hey|thanks|thank you|how are you"
    r")[\s!?.…]*$",
    re.IGNORECASE,
)

# Признаки уточняющего вопроса.
_FOLLOW_UP = re.compile(
    r"^(?:а\s+|и\s+|тогда\s+|and\s+)"
    r"|\b(?:"
    r"он[аи]?|его|её|ее|их|там|"
    r"это|этот|этого|этой|этих|"
    r"такой|такая|такие|"
    r"this|that|it|they"
    r")\b",
    re.IGNORECASE,
)


# Ссылки на источники, сформированные ContextBuilder.
_SOURCE_REFERENCE = re.compile(r"\[S\d+\]")

# Анализ запроса


def chat_only(query: str) -> bool:
    """Проверяет, можно ли обработать запрос без RAG."""

    query = query.strip()

    if not query:
        return True

    # Служебные запросы Open WebUI.
    if query.startswith("### Task:"):
        return True

    return bool(_SMALL_TALK.fullmatch(query))


def is_explicit_request(
    query: str,
    document_ids=None,
) -> bool:
    """Определяет явное обращение к документам."""

    return bool(document_ids or _DOCUMENTS.search(query))


def extract_dialogue(
    history: list[dict],
) -> list[dict]:
    """Извлекает только содержательные реплики диалога.

    Системные инструкции, память и результаты инструментов
    не должны влиять на определение предыдущего вопроса.

    Исходная история при этом не изменяется.
    """

    return [
        message
        for message in history
        if message.get("role") in ("user", "assistant")
        and isinstance(message.get("content"), str)
        and message["content"].strip()
    ]


def resolve_follow_up(
    query: str,
    history: list[dict],
) -> tuple[str, bool]:
    """Дополняет уточняющий вопрос предыдущим запросом.

    Возвращает:
        поисковый запрос;
        признак успешного дополнения.
    """

    if not _FOLLOW_UP.search(query):
        return query, False

    dialogue = extract_dialogue(history)

    if len(dialogue) < 2:
        return query, False

    previous_user = dialogue[-2]
    previous_assistant = dialogue[-1]

    # Проверяем последовательность реплик.
    if previous_user["role"] != "user":
        return query, False

    if previous_assistant["role"] != "assistant":
        return query, False

    # Предыдущий ответ должен содержать ссылки
    # на найденные документальные источники.
    if not _SOURCE_REFERENCE.search(previous_assistant["content"]):
        return query, False

    previous_query = previous_user["content"].strip()

    expanded_query = f"{previous_query}\n{query}"

    return expanded_query, True


# Проверка релевантности


def relevance_threshold(
    mode: str,
    config: RetrievalPolicyConfig,
) -> float | None:
    """Возвращает порог для конкретного метода поиска."""

    thresholds = {
        "dense": config.dense_threshold,
        "bm25": config.bm25_threshold,
        "hybrid": config.hybrid_threshold,
    }

    return thresholds.get(mode)


def relevance_score(result) -> float | None:
    """Берём оценку лучшего по рангу чанка, оставшегося в контексте."""
    if not result.context or not result.reranked:
        return None
    built = getattr(result, "context_result", None)
    if built is None:
        return result.reranked[0].retrieval_score
    best = min(
        (f.best_match for f in built.fragments),
        key=lambda m: (m.rank, m.input_index),
        default=None,
    )
    return best.retrieval_score if best else None


def check_relevance(result, config: RetrievalPolicyConfig) -> bool:
    score = relevance_score(result)
    threshold = relevance_threshold(result.retrieval_mode, config)
    return score is not None and (threshold is None or score >= threshold)


def chat_context(
    engine,
    query: str,
    history: list[dict],
    document_ids=None,
    *,
    log=None,
    config: RetrievalPolicyConfig = DEFAULT_CONFIG,
    structured: bool = False,
):
    """Return accepted RAG context and final chat mode.

    structured=False:
        Return rendered context as a string.

    structured=True:
        Return ContextResult or None.
    """

    query = query.strip()

    explicit = is_explicit_request(
        query,
        document_ids,
    )

    follow_up = False
    threshold = score = None

    def decide(
        mode,
        reason,
        context="",
        context_result=None,
    ):
        if log is not None:
            log.record_decision(
                mode,
                reason,
                explicit=explicit,
                follow_up=follow_up,
                scope_count=(
                    1 if isinstance(document_ids, str) else len(document_ids or ())
                ),
                threshold=threshold,
                decision_score=score,
            )

        if structured:
            return context_result, mode

        return context, mode

    if chat_only(query):
        return decide(
            "chat",
            "chat_only",
        )

    search_query = query

    if config.follow_up_enabled and not document_ids:
        search_query, follow_up = resolve_follow_up(
            query,
            history,
        )

        explicit = explicit or follow_up

    if not engine.documents:
        return decide(
            "empty_index" if explicit else "chat",
            "empty_index",
        )

    if not explicit and not config.implicit_search_enabled:
        return decide(
            "chat",
            "implicit_search_disabled",
        )

    scope = {"document_id": document_ids} if document_ids else {}

    result = engine.search(
        search_query,
        top_k=config.top_k,
        **scope,
    )

    if log is not None:
        log.record_search(
            result,
            config.top_k,
        )

    score = relevance_score(result)

    if score is None:
        reason = "empty_context" if result.reranked else "no_results"

        return decide(
            "no_match" if explicit else "chat",
            reason,
        )

    if not explicit:
        threshold = relevance_threshold(
            result.retrieval_mode,
            config,
        )

        if not check_relevance(result, config):
            return decide(
                "chat",
                "below_threshold",
            )

    built = getattr(
        result,
        "context_result",
        None,
    )

    if structured and built is None:
        raise RuntimeError("Accepted RAG result has no structured context")

    return decide(
        result.retrieval_mode,
        "context_accepted",
        context=result.context,
        context_result=built,
    )
