import hashlib
import json
import re
import unicodedata

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from pydantic import JsonValue

from gpthub.memory.enums import Cardinality

from gpthub.memory.models import (
    MemoryCandidate,
    MemoryKey,
)

from gpthub.memory.properties import (
    PropertyRegistry,
    PropertySpec,
    ValueKind,
    create_default_registry,
    normalize_identifier,
)


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFC", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def normalize_label(value: str) -> str:
    return normalize_text(value).casefold()


def canonical_json(value: JsonValue) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


DEFAULT_VALUE_ALIASES = {
    "programming_language": {
        "питон": "python",
        "пайтон": "python",
        "си++": "c++",
        "cpp": "c++",
        "c sharp": "c#",
        "си шарп": "c#",
        "js": "javascript",
        "ts": "typescript",
    },
    "interest": {
        "ml": "machine learning",
        "машинное обучение": "machine learning",
        "nlp": "natural language processing",
        "обработка естественного языка": "natural language processing",
    },
    "vector_database": {
        "квадрант": "qdrant",
    },
    "database": {
        "postgres": "postgresql",
        "постгрес": "postgresql",
        "постгресql": "postgresql",
    },
}


@dataclass(frozen=True, slots=True)
class NormalizedMemory:
    candidate: MemoryCandidate

    key: MemoryKey | None

    normalized_value: str

    identity_hash: str
    content_hash: str

    property_spec: PropertySpec | None


class MemoryNormalizer:
    def __init__(
        self,
        registry: PropertyRegistry | None = None,
        value_aliases: dict[str, dict[str, str]] | None = None,
    ):
        self.registry = registry if registry is not None else create_default_registry()

        aliases = value_aliases if value_aliases is not None else DEFAULT_VALUE_ALIASES

        self._value_aliases = {
            self.registry.resolve(predicate): {
                normalize_label(alias): normalize_label(value)
                for alias, value in mapping.items()
            }
            for predicate, mapping in aliases.items()
        }

    def normalize_key(
        self,
        key: MemoryKey,
    ) -> MemoryKey:

        predicate = self.registry.resolve(key.predicate)

        spec = self.registry.get(predicate)

        cardinality = spec.cardinality if spec is not None else key.cardinality

        return MemoryKey(
            subject=normalize_identifier(key.subject),
            predicate=predicate,
            cardinality=cardinality,
            qualifier=(normalize_text(key.qualifier) if key.qualifier else None),
        )

    @staticmethod
    def _normalize_number(
        value: JsonValue,
        integer: bool = False,
    ) -> str:

        if isinstance(value, bool):
            raise ValueError("Boolean is not a numeric value")

        if not isinstance(value, (str, int, float)):
            raise ValueError("Invalid numeric value")

        raw = str(value).strip()

        # Support unambiguous grouped thousands.
        if re.fullmatch(
            r"[+-]?\d{1,3}(?:[ \u00a0\u202f]\d{3})+"
            r"(?:[.,]\d+)?",
            raw,
        ):
            raw = re.sub(
                r"[ \u00a0\u202f]",
                "",
                raw,
            )

        raw = raw.replace(",", ".")

        if len(raw) > 128:
            raise ValueError("Numeric value too long")

        try:
            number = Decimal(raw)

        except InvalidOperation as error:
            raise ValueError("Invalid numeric value") from error

        if not number.is_finite():
            raise ValueError("Numeric value must be finite")

        if abs(number.adjusted()) > 100:
            raise ValueError("Numeric magnitude is too large")

        if number == 0:
            return "0"

        if integer:
            if number != number.to_integral_value():
                raise ValueError("Expected integer value")

            return str(int(number))

        result = format(number, "f")

        if "." in result:
            result = result.rstrip("0").rstrip(".")

        return result

    @staticmethod
    def _normalize_boolean(
        value: JsonValue,
    ) -> str:

        if isinstance(value, bool):
            return "true" if value else "false"

        if isinstance(value, str):
            normalized = normalize_label(value)

            if normalized in {
                "true",
                "yes",
                "да",
                "1",
            }:
                return "true"

            if normalized in {
                "false",
                "no",
                "нет",
                "0",
            }:
                return "false"

        raise ValueError("Invalid boolean value")

    def normalize_value(
        self,
        value: JsonValue,
        key: MemoryKey | None,
    ) -> str:

        spec = self.registry.get(key.predicate) if key is not None else None

        if spec is None:
            if isinstance(value, str):
                return canonical_json(normalize_text(value))

            return canonical_json(value)

        kind = spec.value_kind

        if kind == ValueKind.INTEGER:
            return self._normalize_number(
                value,
                integer=True,
            )

        if kind == ValueKind.NUMBER:
            return self._normalize_number(value)

        if kind == ValueKind.BOOLEAN:
            return self._normalize_boolean(value)

        if kind == ValueKind.JSON:
            return canonical_json(value)

        if not isinstance(value, str):
            raise ValueError(f"Expected text for {spec.name}")

        if kind == ValueKind.LABEL:
            normalized = normalize_label(value)

            aliases = self._value_aliases.get(
                self.registry.resolve(spec.name),
                {},
            )

            return aliases.get(
                normalized,
                normalized,
            )

        return normalize_text(value)

    def normalize(
        self,
        candidate: MemoryCandidate,
    ) -> NormalizedMemory:

        key = self.normalize_key(candidate.key) if candidate.key is not None else None

        spec = self.registry.get(key.predicate) if key is not None else None

        if key is not None:
            normalized_value = self.normalize_value(
                candidate.value,
                key,
            )

        else:
            normalized_value = normalize_text(candidate.content)

        scope = [
            candidate.scope.scope_type.value,
            candidate.scope.scope_id,
        ]

        identity = {
            "scope": scope,
            "memory_type": candidate.memory_type.value,
        }

        if key is not None:
            identity.update(
                {
                    "subject": key.subject,
                    "predicate": key.predicate,
                    "qualifier": key.qualifier,
                }
            )

            if key.cardinality == Cardinality.MULTIPLE:
                identity["value"] = normalized_value

        else:
            identity["content"] = normalized_value

        content = {
            **identity,
            "value": normalized_value,
        }

        data = candidate.model_dump()

        data.update(
            key=key,
            content=normalize_text(candidate.content),
            category=(
                spec.category
                if spec is not None
                else normalize_identifier(candidate.category)
            ),
        )

        normalized_candidate = MemoryCandidate.model_validate(data)

        return NormalizedMemory(
            candidate=normalized_candidate,
            key=key,
            normalized_value=normalized_value,
            identity_hash=sha256(canonical_json(identity)),
            content_hash=sha256(canonical_json(content)),
            property_spec=spec,
        )
