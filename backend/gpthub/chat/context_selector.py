"""Оценка полезности и отбор элементов контекста."""

from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from math import isfinite, sqrt
from typing import Literal
import re


ContextSource = Literal[
    "rag",
    "history",
    "memory",
    "tools",
]

SOURCES = ("rag", "history", "memory", "tools")

TermExtractor = Callable[
    [str],
    Mapping[Hashable, float],
]


@dataclass(frozen=True)
class ContextItem:
    """Единица информации для контекстного окна."""

    id: str
    source: ContextSource
    content: str
    token_count: int

    # Оценка соответствия текущему запросу
    relevance: float = 0.0

    # Внутренняя значимость информации
    importance: float = 0.0

    # Обязательность включения
    required: bool = False

    # Связанные элементы отбираются целиком
    group_id: str | None = None

    # Дополнительная информация
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.id:
            raise ValueError("ID элемента не может быть пустым")

        if self.source not in SOURCES:
            raise ValueError("Неизвестный источник контекста")

        if not isinstance(self.content, str):
            raise TypeError("Содержимое должно быть строкой")

        if type(self.token_count) is not int or self.token_count < 0:
            raise ValueError("Некорректное количество токенов")

        if not 0 <= self.relevance <= 1:
            raise ValueError("Relevance должна быть от 0 до 1")

        if not 0 <= self.importance <= 1:
            raise ValueError("Importance должна быть от 0 до 1")

        if self.group_id == "":
            raise ValueError("group_id не может быть пустым")


@dataclass(frozen=True)
class SelectorConfig:
    """Настройки алгоритмов оценки полезности."""

    # Веса релевантности и новизны RAG
    relevance_weight: float = 0.65
    novelty_weight: float = 0.35

    # Минимальная стоимость фрагмента при вычислении полезности
    min_token_cost: int = 64

    # Через сколько ходов влияние давности уменьшается вдвое
    history_half_life: float = 5.0

    def __post_init__(self):
        if not 0 <= self.relevance_weight <= 1:
            raise ValueError("Некорректный вес релевантности")

        if not 0 <= self.novelty_weight <= 1:
            raise ValueError("Некорректный вес новизны")

        if abs(self.relevance_weight + self.novelty_weight - 1) > 1e-9:
            raise ValueError("Сумма весов должна быть равна 1")

        if type(self.min_token_cost) is not int or self.min_token_cost <= 0:
            raise ValueError("Минимальная стоимость должна быть положительной")

        if not isfinite(self.history_half_life) or self.history_half_life <= 0:
            raise ValueError("Некорректный период полураспада")


@dataclass(frozen=True)
class ContextGroup:
    """Неделимая группа связанных элементов контекста."""

    items: tuple[ContextItem, ...]

    @property
    def source(self) -> ContextSource:
        return self.items[0].source

    @property
    def token_count(self) -> int:
        return sum(item.token_count for item in self.items)

    @property
    def required(self) -> bool:
        return any(item.required for item in self.items)

    @property
    def relevance(self) -> float:
        return max(item.relevance for item in self.items)

    @property
    def importance(self) -> float:
        return max(item.importance for item in self.items)


def group_items(
    items: list[ContextItem],
) -> list[ContextGroup]:
    """Объединяем связанные элементы, сохраняя исходный порядок."""

    groups = defaultdict(list)
    seen_ids = set()

    for item in items:
        if item.id in seen_ids:
            raise ValueError(f"Повторяющийся ID: {item.id}")

        seen_ids.add(item.id)

        if item.group_id is not None:
            key = (item.source, "group", item.group_id)
        else:
            key = (item.source, "item", item.id)

        groups[key].append(item)

    return [ContextGroup(tuple(group)) for group in groups.values()]


def simple_terms(text: str) -> dict[str, float]:
    """Базовое выделение терминов для автономной работы."""

    return {term: 1.0 for term in re.findall(r"\w+", text.casefold())}


class ContextSelector:
    """Отбор информации с учётом её полезности и стоимости."""

    def __init__(
        self,
        config: SelectorConfig | None = None,
        term_extractor: TermExtractor = simple_terms,
    ):
        self.config = config or SelectorConfig()
        self.term_extractor = term_extractor

    def novelty(
        self,
        query_terms: Mapping[Hashable, float],
        candidate_terms: set,
        covered_terms: set,
    ) -> float:
        """Доля ещё не покрытых терминов запроса."""

        total_weight = sum(query_terms.values())

        if total_weight <= 0:
            return 0.0

        new_terms = candidate_terms.intersection(query_terms).difference(covered_terms)

        return sum(query_terms[term] for term in new_terms) / total_weight

    def rag_utility(
        self,
        relevance: float,
        novelty: float,
        token_count: int,
    ) -> float:
        """Предельная полезность документального фрагмента."""

        value = (
            self.config.relevance_weight * relevance
            + self.config.novelty_weight * novelty
        )

        cost = sqrt(max(self.config.min_token_cost, token_count))

        return value / cost

    def history_utility(
        self,
        group: ContextGroup,
        age: int,
    ) -> float:
        """Полезность предыдущего хода диалога."""

        recency = 2 ** (-age / self.config.history_half_life)

        return 0.5 * group.relevance + 0.3 * recency + 0.2 * group.importance

    def memory_utility(
        self,
        group: ContextGroup,
    ) -> float:
        """Полезность воспоминания."""

        freshness = max(item.metadata.get("freshness", 1.0) for item in group.items)

        if not 0 <= freshness <= 1:
            raise ValueError("Freshness должна быть от 0 до 1")

        return 0.5 * group.relevance + 0.3 * group.importance + 0.2 * freshness

    def tool_utility(
        self,
        group: ContextGroup,
    ) -> float:
        """Приоритет необязательных результатов инструментов."""

        return 0.7 * group.relevance + 0.3 * group.importance

    def group_terms(
        self,
        group: ContextGroup,
    ) -> set:
        """Извлекаем термины всех элементов группы."""

        terms = set()

        for item in group.items:
            terms.update(self.term_extractor(item.content))

        return terms

    def select(
        self,
        query: str,
        groups: list[ContextGroup],
        budget: int,
        *,
        already_selected: list[ContextGroup] | None = None,
    ) -> list[ContextGroup]:
        """Выбираем дополнительные группы одного источника."""

        if type(budget) is not int or budget < 0:
            raise ValueError("Некорректный бюджет")

        if not groups:
            return []

        source = groups[0].source

        if any(group.source != source for group in groups):
            raise ValueError("Нельзя смешивать разные источники")

        if any(group.required for group in groups):
            raise ValueError("Обязательные группы должны быть учтены заранее")

        selected = []
        remaining = budget
        candidates = list(enumerate(groups))

        previous = [
            group for group in (already_selected or []) if group.source == source
        ]

        # Для RAG заранее вычисляем термины каждого фрагмента
        query_terms = {}
        terms = {}
        covered = set()

        if source == "rag":
            query_terms = self.term_extractor(query)

            terms = {i: self.group_terms(group) for i, group in candidates}

            for group in previous:
                covered.update(self.group_terms(group))

        while candidates:
            # Оставляем только помещающиеся группы
            available = [
                (i, group) for i, group in candidates if group.token_count <= remaining
            ]

            if not available:
                break

            def score(candidate):
                i, group = candidate

                if source == "rag":
                    # Первый фрагмент сохраняет исходный ранг
                    if not selected and not previous:
                        return -i

                    novelty = self.novelty(
                        query_terms,
                        terms[i],
                        covered,
                    )

                    return self.rag_utility(
                        group.relevance,
                        novelty,
                        group.token_count,
                    )

                if source == "history":
                    age = len(groups) - 1 - i

                    return self.history_utility(
                        group,
                        age,
                    )

                if source == "memory":
                    return self.memory_utility(group)

                return self.tool_utility(group)

            best_index, best_group = max(
                available,
                key=score,
            )

            selected.append(best_group)
            remaining -= best_group.token_count

            if source == "rag":
                covered.update(terms[best_index])

            candidates = [(i, group) for i, group in candidates if i != best_index]

        return selected
