import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from time import perf_counter

from pydantic import JsonValue

from gpthub.memory.enums import (
    ExtractionMethod,
    ExtractionMode,
    MemorySourceType,
    MemoryType,
    VerificationStatus,
)
from gpthub.memory.models import (
    MemoryCandidate,
    MemoryKey,
    MemorySource,
)
from gpthub.memory.properties import (
    PropertyRegistry,
    create_default_registry,
)

from ..router import SUPPRESSION
from .protocols import (
    ExtractionRequest,
    ExtractionResult,
)


@dataclass(frozen=True, slots=True)
class ExtractionRule:
    name: str
    predicate: str
    pattern: str

    confidence: float = 0.95

    transform: Callable[[str], JsonValue] = str


_PROJECT = r"(?:(?:в|для)\s+(?:проект[ае]\s+)?(?P<project>[\w.-]+)\s+)?"
_SEPARATOR = r"(?:\s*(?:[:=—–-]|составляет|равно|теперь|до)\s*|\s+)"


def window_size(text: str) -> int:
    raw = re.sub(r"\s+", "", text.casefold())
    size = int(raw.rstrip("kк")) * (1024 if raw.endswith(("k", "к")) else 1)
    if not 1 <= size <= 100_000_000:
        raise ValueError("Invalid context window")
    return size


DEFAULT_RULES = (
    ExtractionRule(
        "plan_ru", "goal", r"(?:я\s+)?(?:планирую|собираюсь)\s+(?P<value>[^.!?;\n]+)"
    ),
    ExtractionRule(
        "decision_ru",
        "decision",
        r"(?:мы\s+)?(?:решили|договорились)\s+(?P<value>[^.!?;\n]+)",
    ),
    ExtractionRule(
        "procedure_ru",
        "workflow",
        r"(?:порядок действий|процедура|инструкция)\s*[:—-]\s*(?P<value>[^.!?;\n]+)",
    ),
    ExtractionRule(
        "window_ru",
        "context_window",
        _PROJECT
        + r"(?:используем\s+)?(?:контекстное\s+окно|окно\s+контекста|окно|контекст)"
        + _SEPARATOR
        + r"(?P<value>\d+(?:[ \u00a0]\d{3})*[kк]?)(?:\s+токен\w*)?",
        transform=window_size,
    ),
    ExtractionRule(
        "window_change_ru",
        "context_window",
        _PROJECT
        + r"(?:(?P<actor>[\w-]+)\s+)?(?:увеличил|поднял|изменил|поменял|уменьшил|снизил)[аи]?\s+"
        r"(?:контекстное\s+окно|окно\s+контекста|окно|контекст)"
        r"(?:\s+с\s+\d+[kк]?)?\s+до\s+(?P<value>\d+[kк]?)"
        r"(?:\s+токен\w*)?(?:,\s*(?:потому что|так как)\s+(?P<reason>[^.!?;\n]+))?",
        transform=window_size,
    ),
    ExtractionRule(
        "vector_db_ru",
        "vector_database",
        _PROJECT
        + r"векторная\s+база(?:\s+данных)?"
        + _SEPARATOR
        + r"(?P<value>[\w.-]+)",
    ),
    ExtractionRule(
        "embedding_ru",
        "embedding_model",
        _PROJECT + r"модель\s+эмбеддингов" + _SEPARATOR + r"(?P<value>[\w./-]+)",
    ),
    ExtractionRule(
        "preference_ru", "preference", r"я\s+предпочитаю\s+(?P<value>[^.!?;\n]+)"
    ),
    ExtractionRule(
        name="name_ru",
        predicate="name",
        pattern=r"(?:меня\s+зовут|мо[её]\s+имя)\s+(?P<value>[^\W\d_]+(?:-[^\W\d_]+)*)",
    ),
    ExtractionRule(
        name="name_en",
        predicate="name",
        pattern=r"my\s+name\s+is\s+(?P<value>[\w-]+)",
    ),
    ExtractionRule(
        name="preferred_name_ru",
        predicate="preferred_name",
        pattern=r"называй\s+меня\s+(?P<value>[\w-]+)",
    ),
    ExtractionRule(
        name="preferred_name_en",
        predicate="preferred_name",
        pattern=r"call\s+me\s+(?P<value>[\w-]+)",
    ),
    ExtractionRule(
        name="age_ru",
        predicate="age",
        pattern=(
            r"мне\s+(?:(?:уже|сейчас|теперь)\s+)?(?P<value>\d{1,3})"
            r"\s+(?:лет|год|года)"
        ),
        transform=int,
    ),
    ExtractionRule(
        name="age_en",
        predicate="age",
        pattern=(
            r"i\s+am\s+(?P<value>\d{1,3})"
            r"\s+years?\s+old"
        ),
        transform=int,
    ),
    ExtractionRule(
        name="language_ru",
        predicate="programming_language",
        pattern=(
            r"я\s+(?:программирую|пишу\s+код)"
            r"\s+на\s+(?P<value>[^.!?;\n]+)"
        ),
        confidence=0.93,
    ),
    ExtractionRule(
        name="language_en",
        predicate="programming_language",
        pattern=(
            r"i\s+(?:program|code)\s+in\s+"
            r"(?P<value>[^.!?;\n]+)"
        ),
        confidence=0.93,
    ),
    ExtractionRule(
        name="interest_ru",
        predicate="interest",
        pattern=(
            r"я\s+интересуюсь\s+"
            r"(?P<value>[^.!?;\n]+)"
        ),
        confidence=0.9,
    ),
    ExtractionRule(
        name="interest_en",
        predicate="interest",
        pattern=(
            r"i\s+am\s+interested\s+in\s+"
            r"(?P<value>[^.!?;\n]+)"
        ),
        confidence=0.9,
    ),
)


class RuleBasedExtractor:
    VERSION = "1.0"

    def __init__(
        self,
        registry: PropertyRegistry | None = None,
        rules: tuple[ExtractionRule, ...] = DEFAULT_RULES,
    ):
        self.registry = registry if registry is not None else create_default_registry()

        self._rules = tuple(
            (
                rule,
                re.compile(
                    rule.pattern,
                    re.IGNORECASE,
                ),
            )
            for rule in rules
        )

    @staticmethod
    def _segments(text: str) -> list[str]:
        return [
            segment.strip()
            for segment in re.split(
                r"(?<=[.!?])\s+|[;\n]+|(?:,\s*(?:и\s+)?|\s+и\s+)(?=(?:мне|меня\s+зовут|я\s+(?:предпочитаю|интересуюсь|программирую|пишу\s+код))\b)",
                text,
                flags=re.IGNORECASE,
            )
            if segment.strip()
        ]

    @staticmethod
    def _clean_segment(segment: str) -> str:
        return segment.rstrip(".!?").strip()

    def extract(
        self,
        request: ExtractionRequest,
    ) -> ExtractionResult:

        started = perf_counter()

        result = ExtractionResult(extractor="rule_based")

        if request.mode == ExtractionMode.NONE or SUPPRESSION.search(request.text):
            return result

        explicit = request.mode == ExtractionMode.EXPLICIT

        digest = hashlib.sha256(request.text.encode("utf-8")).hexdigest()

        for segment in self._segments(request.text):
            if "?" in segment or "？" in segment:
                continue
            clean = self._clean_segment(segment)

            for rule, pattern in self._rules:
                match = pattern.fullmatch(clean)

                if match is None:
                    continue

                spec = self.registry.get(rule.predicate)

                if spec is None:
                    continue

                try:
                    value = rule.transform(match.group("value").strip())

                    if rule.predicate == "age":
                        if not 0 <= value <= 130:
                            continue

                    fields = match.groupdict()
                    project = fields.get("project")
                    shared = request.scope.scope_type == "project"
                    if (
                        shared
                        and project
                        and project.casefold() != request.scope.scope_id.casefold()
                    ):
                        result.warnings.append("project_mismatch")
                        continue
                    if spec.category == "project_configuration":
                        if fields.get("actor", "") and fields["actor"].casefold() in {
                            "не",
                            "если",
                            "бы",
                            "когда",
                            "почему",
                        }:
                            continue
                        if isinstance(value, str) and value.casefold() in {
                            "не",
                            "будет",
                            "возможно",
                        }:
                            continue
                        subject = "project" if shared else (project or "project")
                    else:
                        subject = "user"
                    metadata = {
                        k: fields[k] for k in ("actor", "reason") if fields.get(k)
                    }

                    source = MemorySource(
                        source_type=(
                            MemorySourceType.EXPLICIT
                            if explicit
                            else MemorySourceType.USER_MESSAGE
                        ),
                        extraction_method=(ExtractionMethod.RULE_BASED),
                        actor_id=request.access.user_id,
                        chat_id=request.access.chat_id,
                        message_id=request.access.message_id,
                        evidence=match.group(0),
                        source_digest=digest,
                        extractor_version=self.VERSION,
                        confidence=rule.confidence,
                    )

                    kind = {
                        "goal": MemoryType.PROSPECTIVE,
                        "decision": MemoryType.EPISODIC,
                        "workflow": MemoryType.PROCEDURAL,
                    }.get(rule.predicate, MemoryType.SEMANTIC)
                    candidate = MemoryCandidate(
                        scope=request.scope,
                        memory_type=kind,
                        category=spec.category,
                        content=match.group(0),
                        key=MemoryKey(
                            subject=subject,
                            predicate=spec.name,
                            cardinality=spec.cardinality,
                        ),
                        value=value,
                        source=source,
                        metadata=metadata,
                        expires_at=(
                            source.observed_at + timedelta(days=365)
                            if rule.predicate == "age"
                            else None
                        ),
                        importance=spec.importance,
                        confidence=rule.confidence,
                        stability=spec.stability,
                        verification_status=(
                            VerificationStatus.CONFIRMED
                            if explicit
                            else VerificationStatus.UNVERIFIED
                        ),
                    )

                    if rule.predicate == "programming_language":
                        languages = re.split(
                            r"\s+(?:и|and)\s+|,\s*", value, flags=re.IGNORECASE
                        )
                        if all(re.fullmatch(r"[\w.+#-]+", lang) for lang in languages):
                            for language in languages:
                                data = candidate.model_dump(exclude={"id"})
                                if len(languages) > 1:
                                    data["source"] = source.model_dump(exclude={"id"})
                                    data["source"]["evidence"] = language
                                data.update(
                                    value=language,
                                    content=f"Я программирую на {language}"
                                    if rule.name.endswith("_ru")
                                    else f"I code in {language}",
                                )
                                result.candidates.append(
                                    MemoryCandidate.model_validate(data)
                                )
                        else:
                            result.warnings.append("ambiguous_language")
                    else:
                        result.candidates.append(candidate)

                    break

                except (ValueError, TypeError):
                    result.warnings.append(f"Invalid value for {rule.name}")

        result.elapsed_ms = (perf_counter() - started) * 1000

        return result
