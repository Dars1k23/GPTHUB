from dataclasses import dataclass, field

from .token_budget import (
    TokenBudgetConfig,
    TokenCounter,
    TokenBudget,
    BudgetAllocator,
)

from .context_selector import (
    ContextItem,
    ContextGroup,
    ContextSelector,
    SOURCES,
    group_items,
)

from gpthub.observability.context_trace import (
    ContextTrace,
)


# =========================================================
# Assembly result
# =========================================================


@dataclass(frozen=True)
class AssembledContext:
    messages: list[dict]

    token_count: int
    token_budget: int

    allocation: dict[str, int]

    selected_ids: tuple[str, ...]
    excluded_ids: tuple[str, ...]

    references: dict[str, str]

    source_usage: dict[str, int] = field(
        default_factory=dict,
    )

    mandatory_tokens: int = 0
    initial_token_count: int = 0

    redistribution_rounds: int = 0
    redistributed_ids: tuple[str, ...] = ()

    @property
    def remaining_tokens(self):
        return self.token_budget - self.token_count

    @property
    def utilization(self):
        return self.token_count / self.token_budget


class ContextOverflowError(ValueError):
    pass


# =========================================================
# Context assembler
# =========================================================


class ContextAssembler:
    def __init__(
        self,
        counter: TokenCounter,
        config: TokenBudgetConfig | None = None,
        allocator: BudgetAllocator | None = None,
        selector: ContextSelector | None = None,
    ):
        self.counter = counter
        self.config = config or TokenBudgetConfig()
        self.allocator = allocator or BudgetAllocator()
        self.selector = selector or ContextSelector()

    # -----------------------------------------------------
    # Message rendering
    # -----------------------------------------------------

    def _render(
        self,
        system_prompt,
        query,
        items,
    ):
        messages = [
            {
                "role": "system",
                "content": system_prompt,
            }
        ]

        documents = []
        memories = []
        tools = []

        references = {}

        for item in items:
            if item.source == "history":
                role = item.metadata.get("role")

                if role not in ("user", "assistant"):
                    raise ValueError(f"Invalid history role: {role}")

                messages.append(
                    {
                        "role": role,
                        "content": item.content,
                    }
                )

            elif item.source == "rag":
                label = f"S{len(documents) + 1}"

                documents.append(f"[{label}]\n{item.content}")

                references[label] = item.id

            elif item.source == "memory":
                memories.append(item.content)

            elif item.source == "tools":
                name = item.metadata.get(
                    "name",
                    "unknown",
                )

                tools.append(f"Инструмент {name}:\n{item.content}")

        blocks = []

        if memories:
            blocks.append("Информация о пользователе:\n" + "\n".join(memories))

        if documents:
            blocks.append("Фрагменты документов:\n" + "\n\n".join(documents))

        if tools:
            blocks.append("Результаты инструментов:\n" + "\n\n".join(tools))

        if blocks:
            blocks.append(f"Вопрос пользователя:\n{query}")

            prompt = "\n\n".join(blocks)

        else:
            prompt = query

        messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        return messages, references

    # -----------------------------------------------------
    # Helpers
    # -----------------------------------------------------

    @staticmethod
    def _group_ids(group):
        return {item.id for item in group.items}

    @staticmethod
    def _selected_items(items, groups):
        selected_ids = {item.id for group in groups for item in group.items}

        return [item for item in items if item.id in selected_ids]

    @staticmethod
    def _source_usage(groups):
        usage = {source: 0 for source in SOURCES}

        for group in groups:
            usage[group.source] += group.token_count

        return usage

    @staticmethod
    def _record(
        trace,
        group,
        stage,
        decision,
        reason,
        remaining_tokens=None,
    ):
        if trace is None:
            return

        trace.record(
            group=group,
            stage=stage,
            decision=decision,
            reason=reason,
            remaining_tokens=remaining_tokens,
        )

    def _measure(
        self,
        system_prompt,
        query,
        items,
        groups,
    ):
        selected_items = self._selected_items(
            items,
            groups,
        )

        messages, references = self._render(
            system_prompt,
            query,
            selected_items,
        )

        token_count = self.counter.count_messages(messages)

        return (
            selected_items,
            messages,
            references,
            token_count,
        )

    # -----------------------------------------------------
    # Initial overflow correction
    # -----------------------------------------------------

    def _trim(
        self,
        system_prompt,
        query,
        items,
        selected,
        optional_selected,
        allocation,
        *,
        trace=None,
    ):
        selected = list(selected)
        optional_selected = list(optional_selected)

        while True:
            result = self._measure(
                system_prompt,
                query,
                items,
                selected,
            )

            remaining = self.config.input_budget - result[3]

            if remaining >= 0:
                return selected, optional_selected

            if not optional_selected:
                raise ContextOverflowError("Mandatory context exceeds token budget")

            last_by_source = {}

            for group in optional_selected:
                last_by_source[group.source] = group

            usage = self._source_usage(optional_selected)

            def load_ratio(group):
                source = group.source

                return usage[source] / max(1, allocation[source])

            removed = max(
                last_by_source.values(),
                key=load_ratio,
            )

            self._record(
                trace,
                removed,
                stage="trim",
                decision="removed",
                reason="template_overflow",
                remaining_tokens=remaining,
            )

            selected.remove(removed)
            optional_selected.remove(removed)

    # -----------------------------------------------------
    # Dynamic redistribution
    # -----------------------------------------------------

    def _redistribute(
        self,
        system_prompt,
        query,
        items,
        optional,
        selected,
        allocation,
        *,
        trace=None,
    ):
        selected = list(selected)

        redistributed_ids = []
        rounds = 0

        while True:
            current = self._measure(
                system_prompt,
                query,
                items,
                selected,
            )

            remaining = self.config.input_budget - current[3]

            if remaining <= 0:
                break

            selected_ids = {item.id for group in selected for item in group.items}

            remaining_groups = [
                group
                for group in optional
                if self._group_ids(group).isdisjoint(selected_ids)
            ]

            if not remaining_groups:
                break

            optional_selected = [group for group in selected if not group.required]

            usage = self._source_usage(optional_selected)

            def source_priority(source):
                weight = self.allocator.weights[source]

                return usage[source] / weight

            ordered_sources = sorted(
                (
                    source
                    for source in SOURCES
                    if any(group.source == source for group in remaining_groups)
                ),
                key=source_priority,
            )

            added = False

            for source in ordered_sources:
                candidates = [
                    group for group in remaining_groups if group.source == source
                ]

                while candidates:
                    # Ranking is speculative here.
                    # Only the first candidate is tested.
                    ranked = self.selector.select(
                        query=query,
                        groups=candidates,
                        budget=remaining,
                        already_selected=selected,
                    )

                    if not ranked:
                        break

                    candidate = ranked[0]

                    trial = selected + [candidate]

                    trial_result = self._measure(
                        system_prompt,
                        query,
                        items,
                        trial,
                    )

                    trial_remaining = self.config.input_budget - trial_result[3]

                    if trial_remaining >= 0:
                        selected.append(candidate)

                        redistributed_ids.extend(item.id for item in candidate.items)

                        self._record(
                            trace,
                            candidate,
                            stage="redistribution",
                            decision="selected",
                            reason="redistributed",
                            remaining_tokens=trial_remaining,
                        )

                        rounds += 1
                        added = True

                        break

                    self._record(
                        trace,
                        candidate,
                        stage="redistribution",
                        decision="skipped",
                        reason="template_overflow",
                        remaining_tokens=trial_remaining,
                    )

                    candidates.remove(candidate)

                if added:
                    break

            if not added:
                break

        return (
            selected,
            tuple(redistributed_ids),
            rounds,
        )

    # -----------------------------------------------------
    # Main pipeline
    # -----------------------------------------------------

    def assemble(
        self,
        system_prompt,
        query,
        items,
        *,
        trace: ContextTrace | None = None,
    ):
        if not query.strip():
            raise ValueError("Query cannot be empty")

        items = list(items)

        budget = TokenBudget(self.config)
        groups = group_items(items)

        required = [group for group in groups if group.required]

        optional = [group for group in groups if not group.required]

        # -------------------------------------------------
        # Stage 1: mandatory context
        # -------------------------------------------------

        if trace is not None:
            trace.start_stage("mandatory")

        try:
            mandatory_result = self._measure(
                system_prompt,
                query,
                items,
                required,
            )

            mandatory_tokens = mandatory_result[3]

            if not budget.consume(mandatory_tokens):
                raise ContextOverflowError("Mandatory context exceeds token budget")

            for group in required:
                self._record(
                    trace,
                    group,
                    stage="initial",
                    decision="selected",
                    reason="required",
                    remaining_tokens=budget.remaining_tokens,
                )

        finally:
            if trace is not None:
                trace.finish_stage("mandatory")

        # -------------------------------------------------
        # Stage 2: weighted allocation
        # -------------------------------------------------

        if trace is not None:
            trace.start_stage("allocation")

        try:
            by_source = {
                source: [group for group in optional if group.source == source]
                for source in SOURCES
            }

            demands = {
                source: sum(group.token_count for group in source_groups)
                for source, source_groups in by_source.items()
            }

            allocation = self.allocator.allocate(
                budget.remaining_tokens,
                demands,
            )

        finally:
            if trace is not None:
                trace.finish_stage("allocation")

        selected = list(required)
        optional_selected = []

        # -------------------------------------------------
        # Stage 3: initial selection
        # -------------------------------------------------

        if trace is not None:
            trace.start_stage("selection")

        try:
            for source in SOURCES:
                chosen = self.selector.select(
                    query=query,
                    groups=by_source[source],
                    budget=allocation[source],
                    already_selected=selected,
                    trace=trace,
                    stage="initial",
                )

                selected.extend(chosen)
                optional_selected.extend(chosen)

        finally:
            if trace is not None:
                trace.finish_stage("selection")

        # -------------------------------------------------
        # Stage 4: actual token budget correction
        # -------------------------------------------------

        if trace is not None:
            trace.start_stage("trim")

        try:
            selected, optional_selected = self._trim(
                system_prompt,
                query,
                items,
                selected,
                optional_selected,
                allocation,
                trace=trace,
            )

            initial_result = self._measure(
                system_prompt,
                query,
                items,
                selected,
            )

            initial_token_count = initial_result[3]

        finally:
            if trace is not None:
                trace.finish_stage("trim")

        # -------------------------------------------------
        # Stage 5: dynamic redistribution
        # -------------------------------------------------

        if trace is not None:
            trace.start_stage("redistribution")

        try:
            (
                selected,
                redistributed_ids,
                rounds,
            ) = self._redistribute(
                system_prompt,
                query,
                items,
                optional,
                selected,
                allocation,
                trace=trace,
            )

        finally:
            if trace is not None:
                trace.finish_stage("redistribution")

        # -------------------------------------------------
        # Stage 6: final validation
        # -------------------------------------------------

        if trace is not None:
            trace.start_stage("final")

        try:
            (
                final_items,
                messages,
                references,
                total_tokens,
            ) = self._measure(
                system_prompt,
                query,
                items,
                selected,
            )

            if total_tokens > self.config.input_budget:
                raise ContextOverflowError("Final context exceeds token budget")

            selected_ids = tuple(item.id for item in final_items)

            selected_set = set(selected_ids)

            excluded_ids = tuple(
                item.id for item in items if item.id not in selected_set
            )

            remaining = self.config.input_budget - total_tokens

            for group in groups:
                included = self._group_ids(group).issubset(selected_set)

                self._record(
                    trace,
                    group,
                    stage="final",
                    decision=("included" if included else "excluded"),
                    reason=("final_selection" if included else "not_selected"),
                    remaining_tokens=remaining,
                )

            return AssembledContext(
                messages=messages,
                token_count=total_tokens,
                token_budget=self.config.input_budget,
                allocation=allocation,
                selected_ids=selected_ids,
                excluded_ids=excluded_ids,
                references=references,
                source_usage=self._source_usage(selected),
                mandatory_tokens=mandatory_tokens,
                initial_token_count=initial_token_count,
                redistribution_rounds=rounds,
                redistributed_ids=redistributed_ids,
            )

        finally:
            if trace is not None:
                trace.finish_stage("final")
