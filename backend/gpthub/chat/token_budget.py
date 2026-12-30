import os
from math import isfinite
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class TokenBudgetConfig:
    """Конфигурация контекстного окна LLM."""

    context_window: int = 8192
    output_reserve: int = 2048
    safety_margin: int = 256

    @classmethod
    def from_env(cls):
        """Один набор параметров на весь срок работы HTTP-сервиса."""
        config = cls(
            context_window=int(os.getenv("OLLAMA_NUM_CTX", cls.context_window)),
            output_reserve=int(os.getenv("OLLAMA_NUM_PREDICT", cls.output_reserve)),
            safety_margin=int(os.getenv("CONTEXT_SAFETY_MARGIN", cls.safety_margin)),
        )
        if not config.output_reserve:
            raise ValueError("OLLAMA_NUM_PREDICT должен быть положительным")
        return config

    def __post_init__(self):
        if any(type(n) is not int for n in (self.context_window, self.output_reserve, self.safety_margin)):
            raise ValueError("Параметры бюджета должны быть целыми числами")
        if self.context_window <= 0:
            raise ValueError("Context window must be positive")

        if self.output_reserve < 0:
            raise ValueError("Output reserve cannot be negative")

        if self.safety_margin < 0:
            raise ValueError("Safety margin cannot be negative")

        if self.input_budget <= 0:
            raise ValueError("Input budget must be positive")

    @property
    def input_budget(self) -> int:
        """Максимальное количество входных токенов."""
        return self.context_window - self.output_reserve - self.safety_margin


class TokenizerProtocol(Protocol):
    """Интерфейс совместимого токенизатора."""

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
    ) -> list[int]: ...

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
    ) -> list[int]: ...


class TokenCounter:
    """Подсчёт токенов генеративной модели."""

    def __init__(self, tokenizer: TokenizerProtocol):
        self.tokenizer = tokenizer

    def count_text(self, text: str) -> int:
        """Количество токенов отдельного текста."""
        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=False,
            )
        )

    def count_messages(self, messages: list[dict]) -> int:
        """Количество токенов полного диалога."""
        tokens = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )

        return len(tokens)


class TokenBudget:
    """Учёт расхода токенов в рамках одного запроса."""

    def __init__(self, config: TokenBudgetConfig):
        self.config = config
        self._used_tokens = 0

    @property
    def used_tokens(self) -> int:
        """Количество использованных токенов."""
        return self._used_tokens

    @property
    def remaining_tokens(self) -> int:
        """Количество доступных токенов."""
        return self.config.input_budget - self._used_tokens

    def can_fit(self, tokens: int) -> bool:
        """Проверка возможности размещения токенов."""
        if tokens < 0:
            raise ValueError("Token count cannot be negative")

        return tokens <= self.remaining_tokens

    def consume(self, tokens: int) -> bool:
        """Расход бюджета при наличии свободного места."""
        if not self.can_fit(tokens):
            return False

        self._used_tokens += tokens
        return True


class BudgetAllocator:
    """Динамическое распределение бюджета токенов."""

    DEFAULT_WEIGHTS = {
        "rag": 0.50,
        "history": 0.20,
        "memory": 0.05,
        "tools": 0.25,
    }

    def __init__(
        self,
        weights: dict[str, float] | None = None,
    ):
        self.weights = dict(self.DEFAULT_WEIGHTS if weights is None else weights)

        if not self.weights:
            raise ValueError("Weights cannot be empty")

        if any(not isfinite(w) or w <= 0 for w in self.weights.values()):
            raise ValueError("Weights must be positive")

    def allocate(
        self,
        available_tokens: int,
        demands: dict[str, int],
    ) -> dict[str, int]:
        """Распределение токенов с учётом потребностей."""

        if available_tokens < 0:
            raise ValueError("Budget cannot be negative")

        if any(d < 0 for d in demands.values()):
            raise ValueError("Demand cannot be negative")

        if demands.keys() - self.weights.keys():
            raise ValueError("Unknown budget component")

        allocation = {name: 0 for name in demands}

        remaining = available_tokens

        while remaining > 0:
            # Компоненты, которым ещё нужны токены
            active = [name for name in demands if allocation[name] < demands[name]]

            if not active:
                break

            # Сумма весов активных компонентов
            total_weight = sum(self.weights[name] for name in active)

            # Бюджет на начало текущей итерации
            round_budget = remaining
            distributed = 0

            for name in active:
                share = int(round_budget * self.weights[name] / total_weight)

                unmet_demand = demands[name] - allocation[name]

                granted = min(share, unmet_demand)

                allocation[name] += granted
                distributed += granted

            # Обработка остатка после округления
            if distributed == 0:
                name = max(active, key=lambda n: self.weights[n])

                allocation[name] += 1
                distributed = 1

            remaining -= distributed

        return allocation
