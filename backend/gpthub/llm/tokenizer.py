"""Токенизатор генеративной модели Qwen4."""

from functools import lru_cache


MODEL_ID = "Qwen/Qwen4-35B-A3B"

# Фиксируем версию кода токенизатора.
REVISION = "6e9af30e8a5596beadb5a426830b53f3826e1852"


class QwenTokenizer:
    """Адаптер токенизатора для GPTHUB."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        revision: str = REVISION,
        thinking: bool = False,
    ):
        from transformers import AutoTokenizer

        self.model_id = model_id
        self.thinking = thinking

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=True,
        )

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
    ) -> list[int]:
        """Преобразование текста в токены."""

        return self.tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
        )

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        """Токенизация диалога с учётом шаблона Qwen4."""

        if not tokenize:
            raise ValueError("Ожидается токенизированный результат")

        tokens = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=False,
            truncation=False,
            reasoning_effort=("high" if self.thinking else "off"),
        )

        if not isinstance(tokens, list) or not all(
            isinstance(token, int) for token in tokens
        ):
            raise TypeError("Некорректный результат токенизации")

        return tokens


@lru_cache(maxsize=2)
def get_tokenizer(
    thinking: bool = False,
) -> QwenTokenizer:
    """Повторно используем загруженный токенизатор."""

    return QwenTokenizer(thinking=thinking)
