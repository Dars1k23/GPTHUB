import unittest

from gpthub.chat.context_assembler import (
    ContextAssembler,
    ContextOverflowError,
)

from gpthub.chat.context_selector import (
    ContextItem,
)

from gpthub.chat.token_budget import (
    TokenCounter,
    TokenBudgetConfig,
)


class MockTokenizer:
    def encode(
        self,
        text,
        add_special_tokens=False,
    ):
        return list(range(len(text)))

    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        add_generation_prompt=True,
    ):
        size = sum(len(message["content"]) + 4 for message in messages)

        if add_generation_prompt:
            size += 3

        return list(range(size))


class RedistributionTests(unittest.TestCase):
    def setUp(self):
        self.counter = TokenCounter(MockTokenizer())

        self.config = TokenBudgetConfig(
            context_window=1000,
            output_reserve=200,
            safety_margin=50,
        )

        self.assembler = ContextAssembler(
            counter=self.counter,
            config=self.config,
        )

    def rag(
        self,
        item_id,
        content,
        tokens,
        relevance=0.9,
    ):
        return ContextItem(
            id=item_id,
            source="rag",
            content=content,
            token_count=tokens,
            relevance=relevance,
        )

    def history(
        self,
        item_id,
        content,
        tokens,
        **kwargs,
    ):
        return ContextItem(
            id=item_id,
            source="history",
            content=content,
            token_count=tokens,
            relevance=0.8,
            metadata={"role": "user"},
            **kwargs,
        )

    def test_redistribution_adds_fragment(self):
        items = [
            self.rag("A", "gradient " * 30, 270),
            self.rag("B", "learning " * 30, 270),
            self.history("H", "x" * 1000, 1000),
        ]

        result = self.assembler.assemble(
            system_prompt="Assistant",
            query="gradient learning",
            items=items,
        )

        # Both RAG fragments cannot fit initially.
        self.assertLess(result.allocation["rag"], 540)

        # At least one fragment can fit initially.
        self.assertGreaterEqual(result.allocation["rag"], 270)

        # Redistribution adds the second fragment.
        self.assertEqual(result.selected_ids, ("A", "B"))
        self.assertEqual(result.excluded_ids, ("H",))

        self.assertEqual(result.redistribution_rounds, 1)
        self.assertEqual(len(result.redistributed_ids), 1)

        self.assertIn(
            result.redistributed_ids[0],
            ("A", "B"),
        )

        self.assertGreater(
            result.token_count,
            result.initial_token_count,
        )

        self.assertLessEqual(
            result.token_count,
            result.token_budget,
        )

    def test_final_budget_respected(self):
        items = [
            self.rag(
                str(i),
                f"document {i} " * 50,
                100,
            )
            for i in range(10)
        ]

        result = self.assembler.assemble(
            "Assistant",
            "document",
            items,
        )

        self.assertLessEqual(
            result.token_count,
            result.token_budget,
        )

    def test_no_duplicate_reintroduced(self):
        items = [
            self.rag("A", "gradient descent", 100),
            self.rag("B", "gradient descent", 100),
        ]

        result = self.assembler.assemble(
            "Assistant",
            "gradient descent",
            items,
        )

        self.assertEqual(
            len(result.selected_ids),
            1,
        )

    def test_low_utility_not_reintroduced(self):
        items = [
            self.rag(
                "A",
                "unrelated",
                100,
                relevance=0.0,
            ),
        ]

        result = self.assembler.assemble(
            "Assistant",
            "gradient descent",
            items,
        )

        self.assertEqual(
            result.selected_ids,
            (),
        )

    def test_underestimated_fragment_rejected(self):
        items = [
            self.rag(
                "A",
                "gradient " * 200,
                10,
            ),
        ]

        result = self.assembler.assemble(
            "Assistant",
            "gradient",
            items,
        )

        self.assertNotIn(
            "A",
            result.selected_ids,
        )

    def test_empty_context(self):
        result = self.assembler.assemble(
            "Assistant",
            "Hello",
            [],
        )

        self.assertEqual(
            result.redistribution_rounds,
            0,
        )

        self.assertEqual(
            result.initial_token_count,
            result.token_count,
        )

    def test_required_group_preserved(self):
        items = [
            self.history(
                "H",
                "Required history",
                16,
                required=True,
            ),
            self.rag(
                "A",
                "gradient " * 200,
                10,
            ),
        ]

        result = self.assembler.assemble(
            "Assistant",
            "gradient",
            items,
        )

        self.assertIn(
            "H",
            result.selected_ids,
        )

    def test_mandatory_overflow(self):
        with self.assertRaises(ContextOverflowError):
            self.assembler.assemble(
                "A" * 1000,
                "Hello",
                [],
            )

    def test_source_usage(self):
        items = [
            self.rag("A", "gradient", 8),
            self.history("H", "history", 7),
        ]

        result = self.assembler.assemble(
            "Assistant",
            "gradient",
            items,
        )

        self.assertEqual(
            result.source_usage["rag"],
            8,
        )

        self.assertEqual(
            result.source_usage["history"],
            7,
        )

    def test_selected_excluded_partition(self):
        items = [
            self.rag("A", "gradient", 8),
            self.rag("B", "gradient", 8),
            self.rag("C", "learning", 8),
        ]

        result = self.assembler.assemble(
            "Assistant",
            "gradient learning",
            items,
        )

        selected = set(result.selected_ids)
        excluded = set(result.excluded_ids)

        self.assertFalse(selected & excluded)

        self.assertEqual(
            selected | excluded,
            {"A", "B", "C"},
        )

    def test_references_match_selected(self):
        items = [
            self.rag("A", "gradient", 8),
            self.rag("B", "gradient", 8),
            self.rag("C", "learning", 8),
        ]

        result = self.assembler.assemble(
            "Assistant",
            "gradient learning",
            items,
        )

        self.assertEqual(
            set(result.references.values()),
            set(result.selected_ids),
        )

    def test_redistributed_ids_are_selected(self):
        items = [
            self.rag("A", "gradient " * 30, 270),
            self.rag("B", "learning " * 30, 270),
            self.history("H", "history " * 20, 160),
        ]

        result = self.assembler.assemble(
            "Assistant",
            "gradient learning",
            items,
        )

        self.assertTrue(set(result.redistributed_ids) <= set(result.selected_ids))


if __name__ == "__main__":
    unittest.main()
