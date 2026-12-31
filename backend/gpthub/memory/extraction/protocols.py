from dataclasses import dataclass, field
from typing import Protocol

from gpthub.memory.enums import ExtractionMode

from gpthub.memory.models import (
    MemoryAccessContext,
    MemoryCandidate,
    ScopeRef,
)


@dataclass(frozen=True, slots=True)
class ExtractionRequest:
    text: str

    access: MemoryAccessContext
    scope: ScopeRef

    mode: ExtractionMode

    context: tuple[str, ...] = ()


@dataclass(slots=True)
class ExtractionResult:
    candidates: list[MemoryCandidate] = field(default_factory=list)

    warnings: list[str] = field(default_factory=list)

    elapsed_ms: float = 0.0

    extractor: str = ""

    degraded: bool = False


class MemoryExtractor(Protocol):
    def extract(
        self,
        request: ExtractionRequest,
    ) -> ExtractionResult: ...


class StructuredLLM(Protocol):
    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
    ) -> str | dict: ...
