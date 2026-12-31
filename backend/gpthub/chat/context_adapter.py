"""Связь фрагментов поиска с кандидатами контекста и исходными метками."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from uuid import UUID

from gpthub.chat.context_selector import ContextItem
from gpthub.chat.token_budget import TokenCounter
from gpthub.memory.models import MemoryResult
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


@dataclass(frozen=True)
class AdaptedMemory:
    items: tuple[ContextItem, ...]

    record_ids: dict[str, UUID] = field(default_factory=dict)

    def resolve_selected(
        self,
        selected_ids: Sequence[str],
    ) -> tuple[UUID, ...]:

        return tuple(
            dict.fromkeys(
                self.record_ids[item_id]
                for item_id in selected_ids
                if item_id in self.record_ids
            )
        )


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

    def adapt_memory(
        self,
        result: MemoryResult | None,
    ) -> AdaptedMemory:

        if result is None:
            return AdaptedMemory(
                items=(),
            )

        items = []
        record_ids = {}

        for hit in result.hits:
            record = hit.record

            if not record.content.strip():
                continue

            item_id = f"memory:{record.id}"

            if item_id in record_ids:
                continue

            data = {"type": record.memory_type.value, "fact": record.content}
            if record.key and record.key.subject != "user":
                data["subject"] = record.key.subject
            if record.key and record.key.predicate == "age":
                data["observed_on"] = (
                    (record.last_confirmed_at or record.created_at).date().isoformat()
                )
            if (
                result.query.include_historical
                or result.query.as_of
                or result.query.time_from
                or result.query.time_to
            ):
                data.update(
                    status=record.status.value,
                    version=record.version,
                    valid_from=record.valid_from.isoformat(),
                )
                ends = [d for d in (record.valid_to, record.expires_at) if d]
                if ends:
                    data["valid_until"] = min(ends).isoformat()
            content = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            item = ContextItem(
                id=item_id,
                source="memory",
                content=content,
                token_count=self.counter.count_text(content),
                relevance=hit.relevance,
                importance=hit.importance,
                required=False,
                metadata={
                    "record_id": str(record.id),
                    "logical_id": str(record.logical_id),
                    "memory_type": record.memory_type.value,
                    "category": record.category,
                    "scope_type": record.scope.scope_type.value,
                    "version": record.version,
                    "status": record.status.value,
                    "freshness": hit.freshness,
                    "confidence": hit.confidence,
                    "memory_utility": hit.utility,
                    "verification_status": (record.verification_status.value),
                    "valid_from": record.valid_from.isoformat(),
                    "valid_to": (
                        record.valid_to.isoformat()
                        if record.valid_to is not None
                        else None
                    ),
                },
            )

            items.append(item)

            record_ids[item_id] = record.id

        return AdaptedMemory(
            items=tuple(items),
            record_ids=record_ids,
        )
