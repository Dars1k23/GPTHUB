"""Связь фрагментов поиска с кандидатами контекста и исходными метками."""

from dataclasses import dataclass, field
from math import isfinite

from gpthub.chat.context_selector import ContextItem
from gpthub.chat.token_budget import TokenCounter
from gpthub.rag.context_builder import (
    ContextFragment,
    ContextResult,
    SourceReference,
)


@dataclass(frozen=True)
class AdaptedRAG:
    items: tuple[ContextItem, ...]
    fragments: dict[str, ContextFragment]
    original_labels: dict[str, str] = field(default_factory=dict)

    def resolve_references(
        self,
        references: dict[str, str],
    ) -> dict[str, tuple[SourceReference, ...]]:

        return {
            label: self.fragments[item_id].sources
            for label, item_id in references.items()
        }


def rank_relevance(rank: int) -> float:

    if type(rank) is not int or rank < 1:
        raise ValueError("Invalid fragment rank")

    return 1.0 / rank**0.5


class ContextAdapter:
    def __init__(self, counter: TokenCounter):
        self.counter = counter

    def adapt_rag(
        self,
        result: ContextResult | None,
    ) -> AdaptedRAG:

        if result is None:
            return AdaptedRAG(
                items=(),
                fragments={},
            )

        items = []
        fragments = {}
        labels = {}

        for index, fragment in enumerate(
            result.fragments,
            start=1,
        ):
            if not fragment.text.strip():
                continue

            item_id = f"rag:{index}"

            relevance = rank_relevance(fragment.rank)

            item = ContextItem(
                id=item_id,
                source="rag",
                content=fragment.text,
                token_count=self.counter.count_text(fragment.text),
                relevance=relevance,
                metadata={
                    "document_id": fragment.document_id,
                    "filename": fragment.filename,
                    "file_type": fragment.file_type,
                    "start": fragment.start,
                    "end": fragment.end,
                    "rank": fragment.rank,
                    "retrieval_score": (
                        fragment.retrieval_score
                        if isfinite(fragment.retrieval_score)
                        else None
                    ),
                    "reranker_score": (
                        fragment.reranker_score
                        if isfinite(fragment.reranker_score)
                        else None
                    ),
                },
            )

            items.append(item)
            fragments[item_id] = fragment
            labels[item_id] = f"S{index}"

        return AdaptedRAG(
            items=tuple(items),
            fragments=fragments,
            original_labels=labels,
        )
