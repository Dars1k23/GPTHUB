import unittest

from gpthub.chat.context_selector import (
    ContextItem,
    ContextSelector,
    group_items,
    simple_terms,
)

from gpthub.observability.context_trace import (
    ContextTrace,
)


class SelectorTraceTests(unittest.TestCase):
    def setUp(self):
        self.selector = ContextSelector(
            term_extractor=simple_terms,
        )

        self.trace = ContextTrace(
            detailed=True,
        )

    def rag(
        self,
        item_id,
        content,
        tokens=100,
        relevance=0.9,
    ):
        return ContextItem(
            id=item_id,
            source="rag",
            content=content,
            token_count=tokens,
            relevance=relevance,
        )

    def select(self, items, budget=500, **kwargs):
        return self.selector.select(
            query="gradient descent",
            groups=group_items(items),
            budget=budget,
            trace=self.trace,
            **kwargs,
        )

    def test_selected_event(self):
        self.select(
            [
                self.rag("A", "gradient descent"),
            ]
        )

        row = self.trace.rows()[0]

        self.assertEqual(row["decision"], "selected")
        self.assertEqual(row["reason"], "highest_utility")
        self.assertEqual(row["item_ids"], ["A"])

    def test_selected_metrics(self):
        self.select(
            [
                self.rag("A", "gradient descent"),
            ]
        )

        row = self.trace.rows()[0]

        self.assertAlmostEqual(row["relevance"], 0.9)
        self.assertAlmostEqual(row["novelty"], 1.0)
        self.assertAlmostEqual(row["redundancy"], 0.0)

        self.assertGreater(row["utility"], 0)

    def test_duplicate_event(self):
        self.select(
            [
                self.rag("A", "gradient descent"),
                self.rag("B", "gradient descent"),
            ]
        )

        duplicates = [
            row for row in self.trace.rows() if row["reason"] == "exact_duplicate"
        ]

        self.assertEqual(len(duplicates), 1)
        self.assertEqual(duplicates[0]["item_ids"], ["B"])

    def test_budget_event(self):
        self.select(
            [
                self.rag("A", "gradient descent", tokens=1000),
            ],
            budget=100,
        )

        row = self.trace.rows()[0]

        self.assertEqual(row["decision"], "skipped")
        self.assertEqual(row["reason"], "insufficient_budget")
        self.assertIsNone(row["utility"])

    def test_low_utility_event(self):
        result = self.select(
            [
                self.rag(
                    "A",
                    "unrelated",
                    relevance=0.0,
                ),
            ]
        )

        self.assertEqual(result, [])

        row = self.trace.rows()[0]

        self.assertEqual(row["reason"], "low_utility")
        self.assertEqual(row["utility"], 0.0)

    def test_redistribution_stage(self):
        self.select(
            [
                self.rag("A", "gradient descent"),
            ],
            stage="redistribution",
        )

        row = self.trace.rows()[0]

        self.assertEqual(row["stage"], "redistribution")

    def test_budget_skip_recorded_once(self):
        self.select(
            [
                self.rag("A", "gradient"),
                self.rag("B", "descent"),
                self.rag("C", "oversized", tokens=1000),
            ]
        )

        skipped = [row for row in self.trace.rows() if row["item_ids"] == ["C"]]

        self.assertEqual(len(skipped), 1)

    def test_remaining_budget(self):
        self.select(
            [
                self.rag("A", "gradient", tokens=100),
                self.rag("B", "descent", tokens=100),
            ],
            budget=300,
        )

        selected = [row for row in self.trace.rows() if row["decision"] == "selected"]

        self.assertEqual(
            [row["remaining_tokens"] for row in selected],
            [300, 200],
        )

    def test_trace_does_not_change_selection(self):
        groups = group_items(
            [
                self.rag("A", "gradient descent"),
                self.rag("B", "gradient descent"),
                self.rag("C", "descent optimization"),
            ]
        )

        without_trace = self.selector.select(
            query="gradient descent",
            groups=groups,
            budget=200,
        )

        with_trace = self.selector.select(
            query="gradient descent",
            groups=groups,
            budget=200,
            trace=self.trace,
        )

        self.assertEqual(without_trace, with_trace)

    def test_summary_only_trace(self):
        trace = ContextTrace(detailed=False)

        self.selector.select(
            query="gradient descent",
            groups=group_items(
                [
                    self.rag("A", "gradient descent"),
                ]
            ),
            budget=500,
            trace=trace,
        )

        self.assertEqual(trace.rows(), [])

        self.assertEqual(
            trace.counters["initial.selected.highest_utility"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
