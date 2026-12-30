"""Сборка контекста перед генерацией ответа LLM."""

from dataclasses import dataclass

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


@dataclass(frozen=True)
class AssembledContext:
    """Результат сборки контекстного окна."""

    messages: list[dict]

    # Фактический размер сформированного диалога
    token_count: int

    # Максимальный входной бюджет
    token_budget: int

    # Предварительное распределение свободного бюджета
    allocation: dict[str, int]

    # Идентификаторы выбранных элементов
    selected_ids: tuple[str, ...]

    # Идентификаторы исключённых элементов
    excluded_ids: tuple[str, ...]

    # Соответствие меток источников исходным элементам
    references: dict[str, str]

    @property
    def remaining_tokens(self) -> int:
        return self.token_budget - self.token_count

    @property
    def utilization(self) -> float:
        return self.token_count / self.token_budget


class ContextOverflowError(ValueError):
    """Обязательная информация превышает контекстное окно."""


class ContextAssembler:
    """Управляет распределением и сборкой контекста LLM."""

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

    def _render(
        self,
        system_prompt: str,
        query: str,
        items: list[ContextItem],
    ) -> tuple[list[dict], dict[str, str]]:
        """Формируем сообщения в формате текстового чата."""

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
                    raise ValueError("Некорректная роль сообщения истории")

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

    def assemble(
        self,
        system_prompt: str,
        query: str,
        items: list[ContextItem],
    ) -> AssembledContext:
        """Собираем контекст в пределах доступного бюджета."""

        if not query.strip():
            raise ValueError("Пустой запрос пользователя")

        budget = TokenBudget(self.config)

        groups = group_items(items)

        # 1. Отделяем обязательные группы
        required = [group for group in groups if group.required]

        optional = [group for group in groups if not group.required]

        def selected_items(selected_groups):
            """Восстанавливаем исходный порядок элементов."""

            ids = {item.id for group in selected_groups for item in group.items}

            return [item for item in items if item.id in ids]

        # 2. Измеряем обязательный контекст вместе с шаблоном
        mandatory_items = selected_items(required)

        mandatory_messages, _ = self._render(
            system_prompt,
            query,
            mandatory_items,
        )

        mandatory_tokens = self.counter.count_messages(mandatory_messages)

        if not budget.consume(mandatory_tokens):
            raise ContextOverflowError(
                f"Обязательный контекст занимает "
                f"{mandatory_tokens} токенов при лимите "
                f"{self.config.input_budget}"
            )

        # 3. Группируем кандидатов по источникам
        by_source = {
            source: [group for group in optional if group.source == source]
            for source in SOURCES
        }

        # 4. Определяем потребности каждого источника
        demands = {
            source: sum(group.token_count for group in source_groups)
            for source, source_groups in by_source.items()
        }

        # 5. Распределяем доступное пространство
        allocation = self.allocator.allocate(
            budget.remaining_tokens,
            demands,
        )

        selected = list(required)
        optional_selected = []

        # 6. Отбираем информацию внутри каждого источника
        for source in SOURCES:
            chosen = self.selector.select(
                query=query,
                groups=by_source[source],
                budget=allocation[source],
                already_selected=selected,
            )

            selected.extend(chosen)
            optional_selected.extend(chosen)

        # 7. Проверяем размер полного диалога
        while True:
            final_items = selected_items(selected)

            messages, references = self._render(
                system_prompt,
                query,
                final_items,
            )

            total_tokens = self.counter.count_messages(messages)

            if total_tokens <= self.config.input_budget:
                break

            # Обязательные группы удалять запрещено
            if not optional_selected:
                raise ContextOverflowError(
                    "Не удалось разместить обязательный контекст"
                )

            # Удаляем наиболее низкоприоритетную
            # необязательную группу внутри каждого источника
            last_by_source = {}

            for group in optional_selected:
                last_by_source[group.source] = group

            # При конфликте источников сокращаем тот,
            # который сильнее использовал свою долю
            def load_ratio(group: ContextGroup):
                used = sum(
                    g.token_count for g in optional_selected if g.source == group.source
                )

                return used / max(
                    1,
                    allocation[group.source],
                )

            removed = max(
                last_by_source.values(),
                key=load_ratio,
            )

            selected.remove(removed)
            optional_selected.remove(removed)

        # 8. Сохраняем информацию об отборе
        selected_ids = tuple(item.id for item in final_items)

        selected_set = set(selected_ids)

        excluded_ids = tuple(item.id for item in items if item.id not in selected_set)

        return AssembledContext(
            messages=messages,
            token_count=total_tokens,
            token_budget=self.config.input_budget,
            allocation=allocation,
            selected_ids=selected_ids,
            excluded_ids=excluded_ids,
            references=references,
        )
