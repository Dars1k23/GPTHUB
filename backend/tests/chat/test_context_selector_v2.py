import unittest

from gpthub.chat.context_selector import (
    ContextItem,
    ContextGroup,
    ContextSelector,
    SelectorConfig,
    group_items,
)


def make_item(
    item_id,
    content,
    relevance=0.9,
    tokens=100,
    **kwargs,
):
    return ContextItem(
        id=item_id,
        source="rag",
        content=content,
        relevance=relevance,
        token_count=tokens,
        **kwargs,
    )


class TestContextSelectorV2(unittest.TestCase):
    def setUp(self):
        self.selector = ContextSelector()

    def select(self, query, items, budget, **kwargs):
        groups = self.selector.select(
            query=query,
            groups=group_items(items),
            budget=budget,
            **kwargs,
        )

        return [item.id for group in groups for item in group.items]

    def test_jaccard_identical(self):
        self.assertEqual(
            self.selector.jaccard(
                {"a", "b"},
                {"a", "b"},
            ),
            1.0,
        )

    def test_jaccard_partial(self):
        self.assertAlmostEqual(
            self.selector.jaccard(
                {"a", "b"},
                {"b", "c"},
            ),
            1 / 3,
        )

    def test_jaccard_disjoint(self):
        self.assertEqual(
            self.selector.jaccard({"a"}, {"b"}),
            0.0,
        )

    def test_jaccard_empty(self):
        self.assertEqual(
            self.selector.jaccard(set(), set()),
            0.0,
        )

    def test_exact_duplicates_removed(self):
        items = [
            make_item("A", "gradient descent", 0.95),
            make_item("B", "gradient descent", 0.94),
            make_item("C", "learning rate", 0.89),
        ]

        result = self.select(
            "gradient descent learning rate",
            items,
            budget=1000,
        )

        self.assertEqual(result, ["A", "C"])

    def test_duplicate_of_previous_group(self):
        previous = group_items(
            [
                make_item("A", "gradient descent"),
            ]
        )

        items = [
            make_item("B", "gradient descent"),
            make_item("C", "learning rate"),
        ]

        result = self.select(
            "gradient descent learning rate",
            items,
            budget=1000,
            already_selected=previous,
        )

        self.assertEqual(result, ["C"])

    def test_redundancy_penalty(self):
        original = self.selector.rag_utility(
            relevance=0.9,
            novelty=0.0,
            token_count=100,
            redundancy=0.0,
        )

        redundant = self.selector.rag_utility(
            relevance=0.9,
            novelty=0.0,
            token_count=100,
            redundancy=1.0,
        )

        self.assertGreater(original, 0)
        self.assertLess(redundant, 0)

    def test_lexical_redundancy(self):
        items = [
            make_item("A", "gradient descent", 0.95),
            make_item("B", "descent gradient", 0.94),
        ]

        result = self.select(
            "gradient descent",
            items,
            budget=1000,
        )

        self.assertEqual(result, ["A"])

    def test_novel_information_selected(self):
        items = [
            make_item("A", "gradient descent", 0.95),
            make_item("B", "gradient descent", 0.94),
            make_item("C", "learning rate", 0.89),
        ]

        result = self.select(
            "gradient descent learning rate",
            items,
            budget=200,
        )

        self.assertEqual(result, ["A", "C"])

    def test_zero_utility_rejected(self):
        items = [
            make_item("A", "unrelated text", 0.0),
        ]

        result = self.select(
            "gradient descent",
            items,
            budget=1000,
        )

        self.assertEqual(result, [])

    def test_budget_not_exceeded(self):
        items = [
            make_item("A", "gradient", tokens=100),
            make_item("B", "descent", tokens=100),
            make_item("C", "learning", tokens=100),
        ]

        result = self.select(
            "gradient descent learning",
            items,
            budget=200,
        )

        self.assertEqual(len(result), 2)

    def test_group_integrity(self):
        items = [
            make_item("A", "gradient", group_id="g1"),
            make_item("B", "descent", group_id="g1"),
        ]

        result = self.select(
            "gradient descent",
            items,
            budget=150,
        )

        self.assertEqual(result, [])

    def test_empty_group_rejected(self):
        with self.assertRaises(ValueError):
            ContextGroup(())

    def test_invalid_redundancy_weight(self):
        with self.assertRaises(ValueError):
            SelectorConfig(redundancy_weight=-0.1)

    def test_invalid_cost_exponent(self):
        with self.assertRaises(ValueError):
            SelectorConfig(cost_exponent=-1)

    def test_invalid_min_utility(self):
        with self.assertRaises(ValueError):
            SelectorConfig(min_utility=-0.1)


if __name__ == "__main__":
    unittest.main()
