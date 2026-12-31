import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from .enums import Cardinality


class ValueKind(StrEnum):
    TEXT = "text"
    LABEL = "label"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    JSON = "json"


def normalize_identifier(value: str) -> str:
    value = unicodedata.normalize("NFC", value)
    value = value.strip().casefold()

    value = re.sub(r"[\s\-]+", "_", value)

    if not value:
        raise ValueError("Empty identifier")

    return value


@dataclass(frozen=True, slots=True)
class PropertySpec:
    name: str
    category: str

    cardinality: Cardinality
    value_kind: ValueKind = ValueKind.TEXT

    importance: float = 0.5
    stability: float = 0.5

    aliases: tuple[str, ...] = ()

    def __post_init__(self):
        if not 0 <= self.importance <= 1:
            raise ValueError("Invalid importance")

        if not 0 <= self.stability <= 1:
            raise ValueError("Invalid stability")


class PropertyRegistry:
    def __init__(
        self,
        properties: tuple[PropertySpec, ...] = (),
    ):
        self._properties: dict[str, PropertySpec] = {}
        self._aliases: dict[str, str] = {}

        for spec in properties:
            self.register(spec)

    def register(self, spec: PropertySpec) -> None:
        name = normalize_identifier(spec.name)

        aliases = {normalize_identifier(alias) for alias in (spec.name, *spec.aliases)}

        if name in self._properties:
            raise ValueError(f"Property already registered: {name}")

        for alias in aliases:
            if alias in self._aliases:
                raise ValueError(f"Alias already registered: {alias}")

        self._properties[name] = spec

        for alias in aliases:
            self._aliases[alias] = name

    def resolve(self, name: str) -> str:
        normalized = normalize_identifier(name)

        return self._aliases.get(
            normalized,
            normalized,
        )

    def get(self, name: str) -> PropertySpec | None:
        return self._properties.get(self.resolve(name))

    def contains(self, name: str) -> bool:
        return self.get(name) is not None

    def all(self) -> tuple[PropertySpec, ...]:
        return tuple(self._properties.values())


DEFAULT_PROPERTIES = (
    PropertySpec(
        name="decision",
        category="episode",
        cardinality=Cardinality.MULTIPLE,
        importance=0.8,
        stability=0.75,
        aliases=("решение",),
    ),
    PropertySpec(
        name="workflow",
        category="procedure",
        cardinality=Cardinality.MULTIPLE,
        importance=0.8,
        stability=0.8,
        aliases=("процедура",),
    ),
    PropertySpec(
        name="name",
        category="identity",
        cardinality=Cardinality.SINGLE,
        value_kind=ValueKind.LABEL,
        importance=0.9,
        stability=0.95,
        aliases=("имя", "first_name"),
    ),
    PropertySpec(
        name="preferred_name",
        category="preference",
        cardinality=Cardinality.SINGLE,
        value_kind=ValueKind.LABEL,
        importance=0.9,
        stability=0.85,
        aliases=("обращение", "preferred name"),
    ),
    PropertySpec(
        name="age",
        category="identity",
        cardinality=Cardinality.SINGLE,
        value_kind=ValueKind.INTEGER,
        importance=0.7,
        stability=0.3,
        aliases=("возраст",),
    ),
    PropertySpec(
        name="education",
        category="education",
        cardinality=Cardinality.MULTIPLE,
        value_kind=ValueKind.LABEL,
        importance=0.8,
        stability=0.75,
        aliases=("образование", "учёба"),
    ),
    PropertySpec(
        name="occupation",
        category="occupation",
        cardinality=Cardinality.MULTIPLE,
        value_kind=ValueKind.LABEL,
        importance=0.8,
        stability=0.6,
        aliases=("работа", "профессия"),
    ),
    PropertySpec(
        name="interest",
        category="interest",
        cardinality=Cardinality.MULTIPLE,
        value_kind=ValueKind.LABEL,
        importance=0.6,
        stability=0.7,
        aliases=("интерес", "увлечение", "hobby"),
    ),
    PropertySpec(
        name="programming_language",
        category="tools",
        cardinality=Cardinality.MULTIPLE,
        value_kind=ValueKind.LABEL,
        importance=0.7,
        stability=0.8,
        aliases=("язык программирования",),
    ),
    PropertySpec(
        name="tool",
        category="tools",
        cardinality=Cardinality.MULTIPLE,
        value_kind=ValueKind.LABEL,
        importance=0.65,
        stability=0.6,
        aliases=("инструмент", "software"),
    ),
    PropertySpec(
        name="device",
        category="device",
        cardinality=Cardinality.MULTIPLE,
        value_kind=ValueKind.LABEL,
        importance=0.75,
        stability=0.7,
        aliases=("устройство", "hardware"),
    ),
    PropertySpec(
        name="project",
        category="project",
        cardinality=Cardinality.MULTIPLE,
        value_kind=ValueKind.LABEL,
        importance=0.85,
        stability=0.7,
        aliases=("проект",),
    ),
    PropertySpec(
        name="preference",
        category="preference",
        cardinality=Cardinality.MULTIPLE,
        value_kind=ValueKind.TEXT,
        importance=0.8,
        stability=0.8,
        aliases=("предпочтение",),
    ),
    PropertySpec(
        name="constraint",
        category="constraint",
        cardinality=Cardinality.MULTIPLE,
        value_kind=ValueKind.TEXT,
        importance=0.9,
        stability=0.7,
        aliases=("ограничение", "требование"),
    ),
    PropertySpec(
        name="context_window",
        category="project_configuration",
        cardinality=Cardinality.SINGLE,
        value_kind=ValueKind.INTEGER,
        importance=0.85,
        stability=0.5,
        aliases=("контекстное окно", "context length"),
    ),
    PropertySpec(
        name="embedding_model",
        category="project_configuration",
        cardinality=Cardinality.SINGLE,
        value_kind=ValueKind.LABEL,
        importance=0.85,
        stability=0.6,
        aliases=("модель эмбеддингов",),
    ),
    PropertySpec(
        name="vector_database",
        category="project_configuration",
        cardinality=Cardinality.SINGLE,
        value_kind=ValueKind.LABEL,
        importance=0.85,
        stability=0.8,
        aliases=("векторная база", "vector db"),
    ),
    PropertySpec(
        name="database",
        category="project_configuration",
        cardinality=Cardinality.MULTIPLE,
        value_kind=ValueKind.LABEL,
        importance=0.8,
        stability=0.8,
        aliases=("база данных",),
    ),
    PropertySpec(
        name="project_state",
        category="project_state",
        cardinality=Cardinality.SINGLE,
        value_kind=ValueKind.TEXT,
        importance=0.75,
        stability=0.3,
        aliases=("состояние проекта",),
    ),
    PropertySpec(
        name="goal",
        category="goal",
        cardinality=Cardinality.MULTIPLE,
        value_kind=ValueKind.TEXT,
        importance=0.85,
        stability=0.6,
        aliases=("цель",),
    ),
)


def create_default_registry() -> PropertyRegistry:
    return PropertyRegistry(DEFAULT_PROPERTIES)
