import hashlib
import unicodedata
from dataclasses import dataclass

from gpthub.memory.models import MemoryCandidate

from ..enums import ExtractionMethod
from .guard import ExtractionGuard
from .normalizer import MemoryNormalizer
from .protocols import ExtractionRequest
from .rules import RuleBasedExtractor


@dataclass(frozen=True, slots=True)
class ValidationResult:
    valid: bool
    reason: str


class EvidenceValidator:
    def __init__(self):
        self.guard = ExtractionGuard()
        self.rules = RuleBasedExtractor()
        self.normalizer = MemoryNormalizer()

    @staticmethod
    def _normalize(text: str) -> str:
        return unicodedata.normalize("NFC", text)

    def validate(
        self,
        candidate: MemoryCandidate,
        request: ExtractionRequest,
    ) -> ValidationResult:

        source = candidate.source

        if candidate.scope != request.scope:
            return ValidationResult(
                False,
                "scope_mismatch",
            )

        if source.actor_id != request.access.user_id:
            return ValidationResult(
                False,
                "actor_mismatch",
            )

        if source.chat_id != request.access.chat_id:
            return ValidationResult(
                False,
                "chat_mismatch",
            )

        if source.message_id != request.access.message_id:
            return ValidationResult(
                False,
                "message_mismatch",
            )

        if not source.evidence:
            return ValidationResult(
                False,
                "missing_evidence",
            )

        digest = hashlib.sha256(request.text.encode("utf-8")).hexdigest()

        if source.source_digest != digest:
            return ValidationResult(
                False,
                "source_digest_mismatch",
            )

        evidence = self._normalize(source.evidence)

        text = self._normalize(request.text)

        if evidence not in text:
            return ValidationResult(
                False,
                "evidence_not_found",
            )

        if source.extraction_method == ExtractionMethod.LLM:
            # Strict properties must be independently derivable from this very turn.
            if candidate.key and self.normalizer.registry.resolve(
                candidate.key.predicate
            ) in {
                "age",
                "name",
                "preferred_name",
                "context_window",
                "embedding_model",
                "vector_database",
            }:
                try:
                    proposed = self.normalizer.normalize(candidate)
                    supported = any(
                        self.normalizer.normalize(fact).content_hash
                        == proposed.content_hash
                        and fact.source.evidence == source.evidence
                        for fact in self.rules.extract(request).candidates
                    )
                except (TypeError, ValueError):
                    supported = False
                if not supported:
                    return ValidationResult(False, "unsupported_value")

        if self.guard.contains_secret(candidate.content) or self.guard.contains_secret(
            str(candidate.value)
        ):
            return ValidationResult(
                False,
                "potential_secret",
            )

        return ValidationResult(
            True,
            "valid_evidence",
        )
