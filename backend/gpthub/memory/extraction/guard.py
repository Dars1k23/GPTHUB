import re
from dataclasses import dataclass

from gpthub.memory.enums import ExtractionMode

from ..router import SUPPRESSION
from .protocols import ExtractionRequest


@dataclass(frozen=True, slots=True)
class GuardDecision:
    allowed: bool
    reason: str


class ExtractionGuard:
    SECRET_PATTERNS = (
        r"\bsk-[a-zA-Z0-9_-]{16,}\b",
        r"\bgh[pousr]_[a-zA-Z0-9]{20,}\b",
        r"\bAKIA[A-Z0-9]{16}\b",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        (
            r"(?:password|пароль|api[_ -]?key"
            r"|access[_ -]?token)"
            r"\s*[:=]\s*\S+"
        ),
    )

    TRANSFORMATION_PATTERNS = (
        r"^переведи\b",
        r"^перепиши\b",
        r"^отредактируй\b",
        r"^исправь\s+опечатки\b",
        r"^представь[,\s]+что\b",
        r"^допустим[,\s]+что\b",
        r"^предположим\b",
        r"^translate\b",
        r"^rewrite\b",
        r"^proofread\b",
        r"^imagine\b",
        r"^suppose\b",
    )

    def __init__(self):
        self._secrets = tuple(
            re.compile(pattern, re.IGNORECASE) for pattern in self.SECRET_PATTERNS
        )

        self._transformations = tuple(
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.TRANSFORMATION_PATTERNS
        )

    def contains_secret(self, text: str) -> bool:
        return any(pattern.search(text) for pattern in self._secrets)

    def evaluate(
        self,
        request: ExtractionRequest,
    ) -> GuardDecision:

        text = request.text.strip()

        if request.mode == ExtractionMode.NONE:
            return GuardDecision(
                False,
                "extraction_disabled",
            )

        if not request.access.can_write(request.scope):
            return GuardDecision(
                False,
                "scope_not_writable",
            )

        if not text:
            return GuardDecision(
                False,
                "empty_message",
            )

        if SUPPRESSION.search(text):
            return GuardDecision(False, "user_requested_suppression")

        # Abstain on ambiguous mixed turns instead of sending them to the extractor.
        if "?" in text or "？" in text:
            return GuardDecision(False, "question")
        if re.search(
            r'["«»“”\x60]|(?:^|\n)\s*>|\b(?:например|допустим|если бы|for example|what if)\b',
            text,
            re.IGNORECASE,
        ):
            return GuardDecision(False, "example_or_quote")

        if re.search(
            r"\b(?:пароль|password|api[ _-]?key|токен доступа|private key)\b",
            text,
            re.IGNORECASE,
        ):
            return GuardDecision(False, "potential_secret")
        if self.contains_secret(text) or any(
            self.contains_secret(part) for part in request.context
        ):
            return GuardDecision(
                False,
                "potential_secret",
            )

        if text.startswith(('"', "'", "«", "```", ">")):
            return GuardDecision(
                False,
                "quoted_content",
            )

        if any(pattern.search(text) for pattern in self._transformations):
            return GuardDecision(
                False,
                "transformation_request",
            )

        return GuardDecision(
            True,
            "allowed",
        )
