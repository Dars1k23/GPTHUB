import unittest

from gpthub.chat.lexical_features import (
    LexicalFeatureExtractor,
    merge_features,
    weighted_jaccard,
    weighted_novelty,
)

from gpthub.chat.context_selector import (
    ContextSelector,
    ContextItem,
    group_items,
)


class LexicalFeaturesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extractor = LexicalFeatureExtractor()

    def test_empty_text(self):
        self.assertEqual(self.extractor(""), {})

    def test_exact_feature(self):
        features = self.extractor("Python")
        self.assertEqual(features["python"], 1.0)

    def test_repetition_does_not_increase_weight(self):
        self.assertEqual(
            self.extractor("gradient"),
            self.extractor("gradient " * 100),
        )

    def test_russian_morphology(self):
        first = self.extractor("градиент")
        second = self.extractor("градиенты")

        self.assertIn("градиент", first)
        self.assertIn("градиент", second)

    def test_mathematical_alias(self):
        for text in (
            "gradient",
            "градиент",
            "∇",
            r"\nabla",
        ):
            features = self.extractor(text)

            self.assertAlmostEqual(
                features["math:gradient"],
                0.6,
            )

    def test_square_root_alias(self):
        for text in (
            "sqrt",
            "√",
            r"\sqrt",
        ):
            self.assertIn(
                "math:sqrt",
                self.extractor(text),
            )

    def test_superscript_preserved(self):
        features = self.extractor("x²")

        self.assertIn("sup:2", features)
        self.assertIn("math:power", features)
        self.assertIn("math:exponent:2", features)

    def test_identifier_components(self):
        features = self.extractor("get_embedding_dimension")

        self.assertIn(
            "get_embedding_dimension",
            features,
        )

        self.assertIn("embedding", features)
        self.assertIn("dimension", features)

    def test_merge_uses_maximum(self):
        result = merge_features(
            {"a": 0.5, "b": 1.0},
            {"a": 0.8, "c": 0.6},
        )

        self.assertEqual(
            result,
            {
                "a": 0.8,
                "b": 1.0,
                "c": 0.6,
            },
        )

    def test_weighted_jaccard_identical(self):
        vector = {"a": 1.0, "b": 0.6}

        self.assertAlmostEqual(
            weighted_jaccard(vector, vector),
            1.0,
        )

    def test_weighted_jaccard_disjoint(self):
        self.assertEqual(
            weighted_jaccard(
                {"a": 1.0},
                {"b": 1.0},
            ),
            0.0,
        )

    def test_weighted_jaccard_partial(self):
        self.assertAlmostEqual(
            weighted_jaccard(
                {"a": 1.0, "b": 0.6},
                {"a": 0.5, "c": 0.4},
            ),
            0.25,
        )

    def test_weighted_jaccard_symmetric(self):
        first = {"a": 1.0, "b": 0.6}
        second = {"a": 0.5, "c": 0.4}

        self.assertAlmostEqual(
            weighted_jaccard(first, second),
            weighted_jaccard(second, first),
        )

    def test_weighted_jaccard_empty(self):
        self.assertEqual(
            weighted_jaccard({}, {}),
            0.0,
        )

    def test_novelty_full_coverage(self):
        self.assertAlmostEqual(
            weighted_novelty(
                {"a": 1.0},
                {"a": 1.0},
                {},
            ),
            1.0,
        )

    def test_novelty_partial_coverage(self):
        self.assertAlmostEqual(
            weighted_novelty(
                {"a": 1.0},
                {"a": 0.8},
                {"a": 0.3},
            ),
            0.5,
        )

    def test_novelty_no_improvement(self):
        self.assertEqual(
            weighted_novelty(
                {"a": 1.0},
                {"a": 0.3},
                {"a": 0.8},
            ),
            0.0,
        )

    def test_novelty_empty_query(self):
        self.assertEqual(
            weighted_novelty(
                {},
                {"a": 1.0},
                {},
            ),
            0.0,
        )

    def test_novelty_telescoping(self):
        query = {"a": 1.0, "b": 0.6}

        first = {"a": 0.5}
        second = {"a": 1.0, "b": 0.6}

        gain1 = weighted_novelty(
            query,
            first,
            {},
        )

        gain2 = weighted_novelty(
            query,
            second,
            first,
        )

        self.assertAlmostEqual(
            gain1 + gain2,
            1.0,
        )

    def test_selector_uses_lexical_features(self):
        selector = ContextSelector(
            term_extractor=self.extractor,
        )

        items = [
            ContextItem(
                id="A",
                source="rag",
                content="unrelated text",
                token_count=100,
                relevance=0.5,
            ),
            ContextItem(
                id="B",
                source="rag",
                content="gradient",
                token_count=100,
                relevance=0.5,
            ),
        ]

        result = selector.select(
            query="градиент",
            groups=group_items(items),
            budget=100,
        )

        self.assertEqual(
            result[0].items[0].id,
            "B",
        )


if __name__ == "__main__":
    unittest.main()
