"""Один ход чата от структурированных источников до готовых сообщений."""

import json
from dataclasses import dataclass
from uuid import UUID

from gpthub.chat.context_adapter import ContextAdapter
from gpthub.chat.context_assembler import AssembledContext, ContextAssembler
from gpthub.chat.context_selector import ContextItem
from gpthub.chat.messages import ParsedConversation
from gpthub.chat.token_budget import (
    TokenBudgetConfig,
    TokenCounter,
)
from gpthub.llm.tokenizer import get_tokenizer
from gpthub.memory.models import MemoryResult
from gpthub.rag.context_builder import ContextResult, SourceReference


@dataclass(frozen=True)
class PreparedContext:
    assembly: AssembledContext

    references: dict[str, tuple[SourceReference, ...]]

    label_map: dict[str, str]

    selected_memory_ids: tuple[UUID, ...] = ()

    @property
    def original_labels(self) -> tuple[str, ...]:

        return tuple(self.label_map)


class ContextPipeline:
    def __init__(
        self,
        counter=None,
        config=None,
    ):
        self.counter = counter if counter is not None else TokenCounter(get_tokenizer())

        self.adapter = ContextAdapter(self.counter)

        self.assembler = ContextAssembler(
            counter=self.counter,
            config=config,
        )

    @property
    def config(self) -> TokenBudgetConfig:
        return self.assembler.config

    def prepare(
        self,
        *,
        query: str,
        turn: ParsedConversation,
        rag_result: ContextResult | None,
        system_prompt: str,
        trace=None,
        memory_result: MemoryResult | None = None,
        include_legacy_profile: bool = True,
    ) -> PreparedContext:
        adapted = self.adapter.adapt_rag(rag_result)
        adapted_memory = self.adapter.adapt_memory(memory_result)
        items = [
            *adapted.items,
            *adapted_memory.items,
        ]

        # Инструкции обязательны и учитываются до распределения бюджета.
        instructions = []

        for message in turn.system_messages:
            instructions.append(message["content"])

        if instructions:
            system_prompt += "\n\n" + "\n\n".join(instructions)

        # Реплики одного хода добавляем и удаляем вместе.
        history_group = -1

        for index, message in enumerate(turn.history):
            role = message["role"]
            content = message["content"]

            if role == "user" or history_group == -1:
                history_group += 1

            items.append(
                ContextItem(
                    id=f"history:{index}",
                    source="history",
                    content=content,
                    token_count=self.counter.count_text(content),
                    relevance=0.5,
                    importance=0.5,
                    group_id=f"turn:{history_group}",
                    metadata={"role": role},
                )
            )

        # Профиль опционален. Связанные результаты текущих инструментов обязательны.
        generation_data = turn.generation_data()

        for index, entry in enumerate(generation_data):
            content = json.dumps(
                entry,
                ensure_ascii=False,
                separators=(",", ":"),
            )

            is_profile = entry["type"] == "profile"
            if not include_legacy_profile and (
                is_profile
                or (entry["type"] == "tool" and entry.get("name") == "recall_memories")
            ):
                continue
            items.append(
                ContextItem(
                    id=f"data:{index}",
                    source=("memory" if is_profile else "tools"),
                    content=content,
                    token_count=self.counter.count_text(content),
                    relevance=0.5 if is_profile else 1.0,
                    importance=1.0,
                    required=not is_profile,
                    group_id=(None if is_profile else "current_tools"),
                    metadata={"json_entry": True},
                )
            )

        result = self.assembler.assemble(
            system_prompt=system_prompt,
            query=query,
            items=items,
            trace=trace,
        )

        references = adapted.resolve_references(result.references)

        label_map = {
            adapted.original_labels[item_id]: label
            for label, item_id in result.references.items()
        }

        return PreparedContext(
            assembly=result,
            references=references,
            label_map=label_map,
            selected_memory_ids=adapted_memory.resolve_selected(result.selected_ids),
        )
