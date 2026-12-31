import unittest

from gpthub.memory.enums import (
    MemoryType,
    MemoryScope,
    MemorySourceType,
    ExtractionMethod,
    Cardinality,
)

from gpthub.memory.models import (
    MemoryCandidate,
    MemorySource,
    MemoryKey,
    ScopeRef,
)

from gpthub.memory.properties import (
    PropertyRegistry,
    PropertySpec,
    ValueKind,
    create_default_registry,
)

from gpthub.memory.extraction.normalizer import (
    MemoryNormalizer,
    normalize_text,
    canonical_json,
)


class TestPropertyRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = create_default_registry()

    def test_alias_resolution(self):
        self.assertEqual(
            self.registry.resolve("Контекстное окно"),
            "context_window",
        )

    def test_cardinality(self):
        self.assertEqual(
            self.registry.get("name").cardinality,
            Cardinality.SINGLE,
        )

        self.assertEqual(
            self.registry.get("interest").cardinality,
            Cardinality.MULTIPLE,
        )

    def test_unknown_property(self):
        self.assertIsNone(self.registry.get("unknown_property"))

    def test_alias_collision(self):
        registry = PropertyRegistry()

        registry.register(
            PropertySpec(
                name="first",
                category="test",
                cardinality=Cardinality.SINGLE,
                aliases=("alias",),
            )
        )

        with self.assertRaises(ValueError):
            registry.register(
                PropertySpec(
                    name="second",
                    category="test",
                    cardinality=Cardinality.SINGLE,
                    aliases=("alias",),
                )
            )


class TestMemoryNormalizer(unittest.TestCase):
    def setUp(self):
        self.normalizer = MemoryNormalizer()

        self.scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-1",
        )

    def candidate(
        self,
        predicate,
        value,
        subject="user",
        cardinality=Cardinality.SINGLE,
        scope=None,
        qualifier=None,
    ):
        return MemoryCandidate(
            scope=scope or self.scope,
            memory_type=MemoryType.SEMANTIC,
            category="test",
            content=f"{subject}: {predicate} = {value}",
            key=MemoryKey(
                subject=subject,
                predicate=predicate,
                cardinality=cardinality,
                qualifier=qualifier,
            ),
            value=value,
            source=MemorySource(
                source_type=MemorySourceType.EXPLICIT,
                extraction_method=ExtractionMethod.MANUAL,
            ),
        )

    def normalize(self, predicate, value, **kwargs):
        return self.normalizer.normalize(
            self.candidate(
                predicate,
                value,
                **kwargs,
            )
        )

    def test_whitespace(self):
        self.assertEqual(
            normalize_text("  Hello   world \n "),
            "Hello world",
        )

    def test_unicode(self):
        self.assertEqual(
            normalize_text("е\u0308"),
            "ё",
        )

    def test_predicate_alias(self):
        first = self.normalize("context_window", 16384)

        second = self.normalize("контекстное окно", 16384)

        self.assertEqual(
            first.content_hash,
            second.content_hash,
        )

    def test_value_alias(self):
        first = self.normalize("programming_language", "Python")

        second = self.normalize("programming_language", "Питон")

        self.assertEqual(
            first.content_hash,
            second.content_hash,
        )

    def test_case_normalization(self):
        first = self.normalize("name", "Семён")
        second = self.normalize("name", "СЕМЁН")

        self.assertEqual(
            first.content_hash,
            second.content_hash,
        )

    def test_single_value_identity(self):
        first = self.normalize("context_window", 8192)

        second = self.normalize("context_window", 16384)

        self.assertEqual(
            first.identity_hash,
            second.identity_hash,
        )

        self.assertNotEqual(
            first.content_hash,
            second.content_hash,
        )

    def test_multiple_value_identity(self):
        first = self.normalize("interest", "ML")

        second = self.normalize("interest", "Philosophy")

        self.assertNotEqual(
            first.identity_hash,
            second.identity_hash,
        )

    def test_registry_cardinality_override(self):
        result = self.normalize(
            "interest",
            "ML",
            cardinality=Cardinality.SINGLE,
        )

        self.assertEqual(
            result.key.cardinality,
            Cardinality.MULTIPLE,
        )

    def test_numeric_normalization(self):
        first = self.normalize("context_window", "16 384")

        second = self.normalize("context_window", 16384)

        self.assertEqual(
            first.content_hash,
            second.content_hash,
        )

    def test_invalid_integer(self):
        with self.assertRaises(ValueError):
            self.normalize("age", 19.5)

    def test_boolean_not_integer(self):
        with self.assertRaises(ValueError):
            self.normalize("age", True)

    def test_preserve_special_characters(self):
        results = [
            self.normalize(
                "programming_language",
                language,
            )
            for language in ("C", "C++", "C#")
        ]

        self.assertEqual(
            len({result.content_hash for result in results}),
            3,
        )

    def test_preserve_negation(self):
        first = self.normalize("preference", "Люблю Python")

        second = self.normalize("preference", "Не люблю Python")

        self.assertNotEqual(
            first.content_hash,
            second.content_hash,
        )

    def test_scope_isolation(self):
        other_scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-2",
        )

        first = self.normalize("name", "Семён")

        second = self.normalize(
            "name",
            "Семён",
            scope=other_scope,
        )

        self.assertNotEqual(
            first.identity_hash,
            second.identity_hash,
        )

    def test_qualifier_isolation(self):
        first = self.normalize(
            "context_window",
            16384,
            qualifier="production",
        )

        second = self.normalize(
            "context_window",
            16384,
            qualifier="development",
        )

        self.assertNotEqual(
            first.identity_hash,
            second.identity_hash,
        )

    def test_canonical_json(self):
        self.assertEqual(
            canonical_json({"b": 2, "a": 1}),
            canonical_json({"a": 1, "b": 2}),
        )

    def test_original_candidate_not_modified(self):
        candidate = self.candidate("имя", "Семён")

        result = self.normalizer.normalize(candidate)

        self.assertEqual(
            candidate.key.predicate,
            "имя",
        )

        self.assertEqual(
            result.key.predicate,
            "name",
        )

    def test_idempotent_normalization(self):
        first = self.normalize(
            "programming_language",
            "Python",
        )

        second = self.normalizer.normalize(first.candidate)

        self.assertEqual(
            first.content_hash,
            second.content_hash,
        )

        self.assertEqual(
            first.identity_hash,
            second.identity_hash,
        )

    def test_boolean_normalization(self):
        registry = create_default_registry()

        registry.register(
            PropertySpec(
                name="enabled",
                category="configuration",
                cardinality=Cardinality.SINGLE,
                value_kind=ValueKind.BOOLEAN,
            )
        )

        normalizer = MemoryNormalizer(registry=registry)

        first = normalizer.normalize(self.candidate("enabled", "да"))

        second = normalizer.normalize(self.candidate("enabled", True))

        self.assertEqual(
            first.content_hash,
            second.content_hash,
        )


if __name__ == "__main__":
    unittest.main()
