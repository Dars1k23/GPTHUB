import re
import unicodedata
from dataclasses import dataclass

from .enums import MemoryIntent


@dataclass(frozen=True, slots=True)
class MemoryRoute:
    intent: MemoryIntent

    payload: str

    confidence: float = 1.0

    explicit: bool = False

    matched_rule: str | None = None


@dataclass(frozen=True, slots=True)
class RouterRule:
    name: str
    intent: MemoryIntent
    pattern: str


# A later opt-out overrides an earlier command in the same turn.
SUPPRESSION = re.compile(
    r"\b(?:не\s+(?:надо\s+)?(?:запоминай(?:те)?|запоминать|сохраняй(?:те)?|сохранять|записывай(?:те)?\s+в\s+память)"
    r"|(?:do\s+not|don['’]t|never)\s+(?:remember|save|memorize|store))\b",
    re.IGNORECASE,
)


DEFAULT_RULES = (
    RouterRule(
        name="suppress_ru",
        intent=MemoryIntent.SUPPRESS,
        pattern=(
            r"^(?:пожалуйста[,\s]+)?"
            r"(?:не\s+запоминай|не\s+сохраняй"
            r"|не\s+записывай\s+в\s+память)"
            r"\b"
        ),
    ),
    RouterRule(
        name="suppress_en",
        intent=MemoryIntent.SUPPRESS,
        pattern=(
            r"^(?:please\s+)?"
            r"(?:do not|don't|never)\s+"
            r"(?:remember|save|memorize)\b"
        ),
    ),
    RouterRule(
        name="forget_ru",
        intent=MemoryIntent.FORGET,
        pattern=(
            r"^(?:пожалуйста[,\s]+)?"
            r"(?:забудь|удали\s+из\s+памяти"
            r"|сотри\s+из\s+памяти)\b"
        ),
    ),
    RouterRule(
        name="forget_en",
        intent=MemoryIntent.FORGET,
        pattern=(
            r"^(?:please\s+)?"
            r"(?:forget|delete\s+from\s+memory"
            r"|remove\s+from\s+memory)\b"
        ),
    ),
    RouterRule(
        name="correct_ru",
        intent=MemoryIntent.CORRECT,
        pattern=(
            r"^(?:пожалуйста[,\s]+)?"
            r"(?:исправь\s+в\s+памяти"
            r"|обнови\s+в\s+памяти"
            r"|измени\s+в\s+памяти)\b"
        ),
    ),
    RouterRule(
        name="correct_en",
        intent=MemoryIntent.CORRECT,
        pattern=(
            r"^(?:please\s+)?"
            r"(?:update|correct|change)"
            r"\s+(?:your\s+)?memory\b"
        ),
    ),
    RouterRule(
        name="remember_ru",
        intent=MemoryIntent.REMEMBER,
        pattern=(
            r"^(?:пожалуйста[,\s]+)?"
            r"(?:запомни|сохрани\s+в\s+памяти"
            r"|запиши\s+в\s+память)\b"
        ),
    ),
    RouterRule(
        name="remember_en",
        intent=MemoryIntent.REMEMBER,
        pattern=(
            r"^(?:please\s+)?"
            r"(?:remember|memorize"
            r"|save\s+to\s+memory)\b"
        ),
    ),
    RouterRule(
        name="inspect_ru",
        intent=MemoryIntent.INSPECT,
        pattern=(
            r"^(?:что\s+ты\s+обо\s+мне\s+помнишь"
            r"|что\s+ты\s+обо\s+мне\s+знаешь"
            r"|покажи\s+(?:мою\s+)?память"
            r"|покажи\s+сохранённые\s+факты)"
        ),
    ),
    RouterRule(
        name="inspect_en",
        intent=MemoryIntent.INSPECT,
        pattern=(
            r"^(?:what\s+do\s+you\s+remember"
            r"\s+about\s+me"
            r"|show\s+(?:my\s+|your\s+)?memory)"
        ),
    ),
    RouterRule(
        name="recall_ru",
        intent=MemoryIntent.RECALL,
        pattern=(
            r"^(?:ты\s+помнишь|помнишь"
            r"|напомни|вспомни)\b"
        ),
    ),
    RouterRule(
        name="recall_en",
        intent=MemoryIntent.RECALL,
        pattern=(
            r"^(?:do\s+you\s+remember"
            r"|recall|remind\s+me)\b"
        ),
    ),
)


class MemoryRouter:
    def __init__(
        self,
        rules: tuple[RouterRule, ...] = DEFAULT_RULES,
    ):
        self._rules = tuple(
            (
                rule,
                re.compile(
                    rule.pattern,
                    flags=re.IGNORECASE,
                ),
            )
            for rule in rules
        )

    @staticmethod
    def _normalize(text: str) -> str:
        return unicodedata.normalize("NFC", text).strip()

    @staticmethod
    def _extract_payload(
        text: str,
        end: int,
    ) -> str:
        payload = text[end:].strip()

        payload = payload.lstrip(" \t\n,:—–-")

        payload = re.sub(
            r"^(?:что|that)\s+",
            "",
            payload,
            flags=re.IGNORECASE,
        )

        return payload.strip()

    def route(self, text: str) -> MemoryRoute:
        normalized = self._normalize(text)

        if SUPPRESSION.search(normalized):
            return MemoryRoute(
                MemoryIntent.SUPPRESS, "", explicit=True, matched_rule="opt_out"
            )

        for rule, pattern in self._rules:
            match = pattern.match(normalized)

            if match is None:
                continue

            payload = self._extract_payload(
                normalized,
                match.end(),
            )

            return MemoryRoute(
                intent=rule.intent,
                payload=payload,
                explicit=True,
                matched_rule=rule.name,
            )

        return MemoryRoute(
            intent=MemoryIntent.GENERAL,
            payload=normalized,
            explicit=False,
        )
