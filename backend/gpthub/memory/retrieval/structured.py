import re

from gpthub.memory.enums import SearchMethod
from gpthub.memory.models import (
    MemoryQuery,
    MemoryRecord,
)
from gpthub.memory.properties import (
    PropertyRegistry,
    create_default_registry,
)

from .models import SearchHit


class StructuredRetriever:
    QUERY_PATTERNS = {
        "goal": (r"\bмои\s+(?:цели|планы)\b", r"\bчто\s+я\s+(?:планирую|собираюсь)\b"),
        "decision": (r"\bчто\s+мы\s+решили\b", r"\bо\s+ч[её]м\s+мы\s+договорились\b"),
        "workflow": (r"\bпорядок\s+действий\b", r"\bмои\s+процедуры\b"),
        "name": (
            r"как\s+меня\s+зовут",
            r"мо[её]\s+имя",
            r"what\s+is\s+my\s+name",
        ),
        "preferred_name": (
            r"как\s+меня\s+называть",
            r"how\s+should\s+you\s+call\s+me",
        ),
        "age": (
            r"\b(?:мой\s+возраст|возраст\s+у\s+меня|у\s+меня\s+возраст)\b",
            r"\bmy\s+age\b",
            r"сколько\s+мне\s+лет",
            r"how\s+old\s+am\s+i",
        ),
        "interest": (
            r"\bчто\s+мне\s+интересно\b",
            r"\bчем\s+я\s+увлекаюсь\b",
            r"чем\s+я\s+интересуюсь",
            r"мои\s+интересы",
            r"my\s+interests",
        ),
        "project": (
            r"над\s+чем\s+я\s+работаю",
            r"мои\s+проекты",
            r"my\s+projects",
        ),
        "preference": (r"что\s+я\s+предпочитаю", r"мои\s+предпочтения"),
        "context_window": (
            r"\bокн\w*\s+контекста\b",
            r"\b(?:какое|размер)\s+(?:у\s+нас\s+)?окн[оа]\b",
            r"контекстн\w*\s+окн\w*",
            r"размер\s+контекста",
            r"context\s+window",
            r"context\s+length",
        ),
        "embedding_model": (
            r"модел\w*\s+эмбеддинг\w*",
            r"embedding\s+model",
        ),
        "vector_database": (
            r"векторн\w*\s+баз\w*",
            r"vector\s+database",
        ),
        "programming_language": (
            r"на\s+каком\s+языке\s+я\s+(?:пишу|программирую)",
            r"язык\w*\s+программирования",
            r"на\s+ч[её]м\s+я\s+программирую",
            r"programming\s+language",
        ),
    }

    def __init__(
        self,
        registry: PropertyRegistry | None = None,
    ):
        self.registry = registry or create_default_registry()

        self.patterns = {
            predicate: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
            for predicate, patterns in self.QUERY_PATTERNS.items()
        }

    def is_listing(self, text, predicate):
        """Only finite, unqualified list requests can use a bounded recent page."""
        return predicate in {
            "interest",
            "programming_language",
            "preference",
            "project",
        } and any(
            pattern.fullmatch(text.strip().rstrip(".?!"))
            for pattern in self.patterns[predicate]
        )

    def detect_predicates(
        self,
        text: str,
    ) -> set[str]:

        detected = set()

        for predicate, patterns in self.patterns.items():
            if any(pattern.search(text) for pattern in patterns):
                detected.add(predicate)

        return detected

    def search(
        self,
        query: MemoryQuery,
        records: list[MemoryRecord],
        top_k: int = 30,
    ) -> list[SearchHit]:

        predicates = self.detect_predicates(query.text)

        if query.predicate:
            predicates.add(self.registry.resolve(query.predicate))

        hits = []

        for record in records:
            if (
                not query.text
                and not query.predicate
                and (query.memory_types or query.categories or query.subject)
            ):
                hits.append(
                    SearchHit(record=record, method=SearchMethod.STRUCTURED, score=1.0)
                )
                continue
            if record.key is None:
                continue

            score = 0.0
            if (
                record.normalized_value
                and query.text.strip().casefold() == record.normalized_value.casefold()
            ):
                score = 1.0

            if record.key.predicate in predicates:
                score = max(score, 0.9)

            if query.predicate:
                if record.key.predicate == (self.registry.resolve(query.predicate)):
                    score = 1.0

            if query.subject:
                if record.key.subject != query.subject:
                    continue

                if score > 0:
                    score = min(1.0, score + 0.1)

            if score <= 0:
                continue

            hits.append(
                SearchHit(
                    record=record,
                    method=SearchMethod.STRUCTURED,
                    score=score,
                )
            )

        hits.sort(
            key=lambda hit: (
                -hit.score,
                -int(hit.record.pinned),
                -hit.record.updated_at.timestamp(),
                str(hit.record.id),
            )
        )

        return hits[:top_k]
