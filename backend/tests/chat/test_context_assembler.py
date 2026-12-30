"""Автономные тесты управления контекстным окном."""

import unittest

from gpthub.chat.token_budget import (
    TokenBudgetConfig,
    TokenCounter,
    TokenBudget,
    BudgetAllocator,
)

from gpthub.chat.context_selector import (
    ContextItem,
    ContextSelector,
    SelectorConfig,
    group_items,
)

from gpthub.chat.context_assembler import (
    ContextAssembler,
    ContextOverflowError,
)


class MockTokenizer:
    """Один символ равен одному условному токену."""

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
        count = sum(len(message["content"]) + 4 for message in messages)

        if add_generation_prompt:
            count += 3

        return list(range(count))


class TokenBudgetTests(unittest.TestCase):
    def test_default_budget(self):
        config = TokenBudgetConfig()
        self.assertEqual(config.input_budget, 5888)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            TokenBudgetConfig(
                context_window=1000,
                output_reserve=2000,
            )

    def test_consumption(self):
        budget = TokenBudget(TokenBudgetConfig())

        self.assertTrue(budget.consume(1000))
        self.assertEqual(budget.remaining_tokens, 4888)

        self.assertFalse(budget.consume(5000))
        self.assertEqual(budget.remaining_tokens, 4888)

    def test_exact_fit(self):
        budget = TokenBudget(TokenBudgetConfig())

        self.assertTrue(budget.consume(5888))
        self.assertEqual(budget.remaining_tokens, 0)
        self.assertFalse(budget.consume(1))

    def test_negative_tokens(self):
        budget = TokenBudget(TokenBudgetConfig())

        with self.assertRaises(ValueError):
            budget.consume(-1)

    def test_token_counter(self):
        counter = TokenCounter(MockTokenizer())

        self.assertEqual(counter.count_text("Hello"), 5)

        messages = [
            {"role": "user", "content": "Hello"},
        ]

        self.assertEqual(
            counter.count_messages(messages),
            12,
        )


class BudgetAllocatorTests(unittest.TestCase):
    def setUp(self):
        self.allocator = BudgetAllocator()

    def test_full_allocation(self):
        demands = {
            "rag": 10000,
            "history": 10000,
            "memory": 10000,
            "tools": 10000,
        }

        result = self.allocator.allocate(
            5000,
            demands,
        )

        self.assertEqual(
            result,
            {
                "rag": 2500,
                "history": 1000,
                "memory": 250,
                "tools": 1250,
            },
        )

    def test_redistribution(self):
        demands = {
            "rag": 0,
            "history": 5000,
            "memory": 5000,
            "tools": 0,
        }

        result = self.allocator.allocate(
            1000,
            demands,
        )

        self.assertEqual(result["rag"], 0)
        self.assertEqual(result["tools"], 0)
        self.assertEqual(result["history"], 800)
        self.assertEqual(result["memory"], 200)

    def test_small_demand(self):
        demands = {
            "rag": 100,
            "history": 200,
            "memory": 50,
            "tools": 0,
        }

        result = self.allocator.allocate(
            5000,
            demands,
        )

        self.assertEqual(result, demands)

    def test_zero_budget(self):
        result = self.allocator.allocate(
            0,
            {"rag": 100, "history": 200},
        )

        self.assertEqual(sum(result.values()), 0)

    def test_unknown_source(self):
        with self.assertRaises(ValueError):
            self.allocator.allocate(
                1000,
                {"unknown": 100},
            )

    def test_budget_invariants(self):
        demands = {
            "rag": 4096,
            "history": 2500,
            "memory": 400,
            "tools": 1300,
        }

        for available in range(0, 10000, 17):
            result = self.allocator.allocate(
                available,
                demands,
            )

            self.assertEqual(
                sum(result.values()),
                min(available, sum(demands.values())),
            )

            for source, tokens in result.items():
                self.assertGreaterEqual(tokens, 0)
                self.assertLessEqual(
                    tokens,
                    demands[source],
                )


class ContextSelectorTests(unittest.TestCase):
    def setUp(self):
        self.selector = ContextSelector()

    def test_novelty(self):
        result = self.selector.novelty(
            query_terms={
                "gradient": 1,
                "descent": 1,
                "learning": 1,
                "rate": 1,
            },
            candidate_terms={
                "descent",
                "learning",
                "rate",
            },
            covered_terms={
                "gradient",
                "descent",
            },
        )

        self.assertAlmostEqual(result, 0.5)

    def test_full_duplicate(self):
        result = self.selector.novelty(
            query_terms={"python": 1},
            candidate_terms={"python"},
            covered_terms={"python"},
        )

        self.assertEqual(result, 0.0)

    def test_shorter_fragment_preferred(self):
        short = self.selector.rag_utility(
            0.9,
            0.5,
            100,
        )

        long = self.selector.rag_utility(
            0.9,
            0.5,
            500,
        )

        self.assertGreater(short, long)

    def test_dynamic_rag_selection(self):
        items = [
            ContextItem(
                "A",
                "rag",
                "gradient descent",
                100,
                relevance=1.0,
            ),
            ContextItem(
                "B",
                "rag",
                "gradient descent",
                100,
                relevance=0.95,
            ),
            ContextItem(
                "C",
                "rag",
                "learning rate",
                100,
                relevance=0.8,
            ),
        ]

        result = self.selector.select(
            query="gradient descent learning rate",
            groups=group_items(items),
            budget=200,
        )

        ids = [group.items[0].id for group in result]

        self.assertEqual(ids, ["A", "C"])

    def test_large_fragment_skipped(self):
        selector = ContextSelector()

        items = [
            ContextItem(
                id="large",
                source="rag",
                content="gradient descent optimization",
                token_count=1000,
                relevance=0.95,
            ),
            ContextItem(
                id="small",
                source="rag",
                content="gradient descent",
                token_count=100,
                relevance=0.85,
            ),
        ]

        result = selector.select(
            query="gradient descent",
            groups=group_items(items),
            budget=200,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].items[0].id, "small")

    def test_history_recency(self):
        items = [
            ContextItem("old", "history", "old", 100),
            ContextItem("new", "history", "new", 100),
        ]

        result = self.selector.select(
            "query",
            group_items(items),
            100,
        )

        self.assertEqual(
            result[0].items[0].id,
            "new",
        )

    def test_memory_importance(self):
        items = [
            ContextItem(
                "A",
                "memory",
                "fact A",
                100,
                importance=0.1,
            ),
            ContextItem(
                "B",
                "memory",
                "fact B",
                100,
                importance=0.9,
            ),
        ]

        result = self.selector.select(
            "query",
            group_items(items),
            100,
        )

        self.assertEqual(
            result[0].items[0].id,
            "B",
        )

    def test_group_integrity(self):
        items = [
            ContextItem(
                "A",
                "history",
                "question",
                100,
                group_id="turn_1",
            ),
            ContextItem(
                "B",
                "history",
                "answer",
                100,
                group_id="turn_1",
            ),
        ]

        groups = group_items(items)

        self.assertEqual(len(groups), 1)

        result = self.selector.select(
            "query",
            groups,
            150,
        )

        self.assertEqual(result, [])

    def test_duplicate_id(self):
        items = [
            ContextItem("A", "rag", "one", 10),
            ContextItem("A", "rag", "two", 10),
        ]

        with self.assertRaises(ValueError):
            group_items(items)

    def test_invalid_relevance(self):
        with self.assertRaises(ValueError):
            ContextItem(
                "A",
                "rag",
                "text",
                100,
                relevance=1.5,
            )

    def test_invalid_weights(self):
        with self.assertRaises(ValueError):
            SelectorConfig(
                relevance_weight=0.8,
                novelty_weight=0.8,
            )


class ContextAssemblerTests(unittest.TestCase):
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

    def test_empty_context(self):
        result = self.assembler.assemble(
            system_prompt="System",
            query="Hello",
            items=[],
        )

        self.assertEqual(len(result.messages), 2)
        self.assertEqual(result.token_budget, 750)
        self.assertEqual(result.selected_ids, ())

    def test_rag_references(self):
        items = [
            ContextItem(
                "chunk_1",
                "rag",
                "Document content",
                16,
                relevance=0.9,
            ),
        ]

        result = self.assembler.assemble(
            "System",
            "Question",
            items,
        )

        self.assertEqual(
            result.references["S1"],
            "chunk_1",
        )

        self.assertIn(
            "[S1]",
            result.messages[-1]["content"],
        )

    def test_mandatory_overflow(self):
        with self.assertRaises(ContextOverflowError):
            self.assembler.assemble(
                "System",
                "X" * 1000,
                [],
            )

    def test_required_tool(self):
        items = [
            ContextItem(
                "tool_1",
                "tools",
                "42",
                2,
                required=True,
                metadata={"name": "calculator"},
            ),
        ]

        result = self.assembler.assemble(
            "System",
            "Calculate",
            items,
        )

        self.assertIn("tool_1", result.selected_ids)
        self.assertIn(
            "42",
            result.messages[-1]["content"],
        )

    def test_required_group(self):
        items = [
            ContextItem(
                "u1",
                "history",
                "Question",
                8,
                group_id="turn_1",
                metadata={"role": "user"},
            ),
            ContextItem(
                "a1",
                "history",
                "Answer",
                6,
                required=True,
                group_id="turn_1",
                metadata={"role": "assistant"},
            ),
        ]

        result = self.assembler.assemble(
            "System",
            "Next question",
            items,
        )

        self.assertEqual(
            result.selected_ids,
            ("u1", "a1"),
        )

    def test_final_budget_check(self):
        # Намеренно занижаем предварительную стоимость.
        # Финальный пересчёт должен обнаружить переполнение.
        items = [
            ContextItem(
                "large",
                "rag",
                "X" * 900,
                10,
            ),
        ]

        result = self.assembler.assemble(
            "System",
            "Question",
            items,
        )

        self.assertLessEqual(
            result.token_count,
            result.token_budget,
        )

        self.assertIn("large", result.excluded_ids)

    def test_history_order(self):
        items = [
            ContextItem(
                "u1",
                "history",
                "First question",
                14,
                group_id="turn_1",
                metadata={"role": "user"},
            ),
            ContextItem(
                "a1",
                "history",
                "First answer",
                12,
                group_id="turn_1",
                metadata={"role": "assistant"},
            ),
        ]

        result = self.assembler.assemble(
            "System",
            "Second question",
            items,
        )

        roles = [message["role"] for message in result.messages]

        self.assertEqual(
            roles,
            ["system", "user", "assistant", "user"],
        )

    def test_mixed_context(self):
        items = [
            ContextItem(
                "doc",
                "rag",
                "Python documentation",
                20,
                relevance=0.9,
            ),
            ContextItem(
                "fact",
                "memory",
                "User knows Python",
                17,
                importance=0.8,
            ),
            ContextItem(
                "tool",
                "tools",
                "Result: 42",
                10,
                required=True,
            ),
        ]

        result = self.assembler.assemble(
            "System",
            "Explain Python",
            items,
        )

        self.assertEqual(len(result.selected_ids), 3)

        self.assertEqual(
            result.token_count,
            self.counter.count_messages(result.messages),
        )

        self.assertLessEqual(
            result.token_count,
            result.token_budget,
        )

        self.assertGreaterEqual(
            result.remaining_tokens,
            0,
        )

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            self.assembler.assemble(
                "System",
                "   ",
                [],
            )


if __name__ == "__main__":
    unittest.main()
