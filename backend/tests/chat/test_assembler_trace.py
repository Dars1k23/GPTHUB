
import json
import unittest

from gpthub.chat.context_assembler import (
    ContextAssembler,
    ContextOverflowError,
)

from gpthub.chat.context_selector import (
    ContextItem,
    ContextSelector,
    simple_terms,
)

from gpthub.chat.token_budget import (
    TokenBudgetConfig,
    TokenCounter,
)

from gpthub.observability.context_trace import (
    ContextTrace,
    assembly_summary,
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
        count = sum(
            len(message["content"]) + 4
            for message in messages
        )

        if add_generation_prompt:
            count += 3

        return list(range(count))


class AssemblerTraceTests(unittest.TestCase):

    def setUp(self):
        self.assembler = ContextAssembler(
            counter=TokenCounter(MockTokenizer()),
            config=TokenBudgetConfig(
                context_window=1000,
                output_reserve=200,
                safety_margin=50,
            ),
            selector=ContextSelector(
                term_extractor=simple_terms,
            ),
        )

        self.trace = ContextTrace(
            detailed=True,
        )

    def rag(
        self,
        item_id,
        content,
        tokens,
        relevance=0.9,
        required=False,
    ):
        return ContextItem(
            id=item_id,
            source="rag",
            content=content,
            token_count=tokens,
            relevance=relevance,
            required=required,
        )

    def history(
        self,
        item_id,
        content,
        tokens,
    ):
        return ContextItem(
            id=item_id,
            source="history",
            content=content,
            token_count=tokens,
            relevance=0.8,
            metadata={"role": "user"},
        )

    def assemble(self, items):
        return self.assembler.assemble(
            system_prompt="Assistant",
            query="gradient learning",
            items=items,
            trace=self.trace,
        )

    def test_all_stages_measured(self):
        self.assemble([])

        expected = {
            "mandatory",
            "allocation",
            "selection",
            "trim",
            "redistribution",
            "final",
        }

        self.assertEqual(
            set(self.trace.timings_ms),
            expected,
        )

    def test_required_event(self):
        self.assemble([
            self.rag(
                "A",
                "gradient",
                8,
                required=True,
            ),
        ])

        required = [
            row
            for row in self.trace.rows()
            if row["reason"] == "required"
        ]

        self.assertEqual(len(required), 1)
        self.assertEqual(
            required[0]["item_ids"],
            ["A"],
        )

    def test_final_included(self):
        self.assemble([
            self.rag("A", "gradient", 8),
        ])

        final = [
            row
            for row in self.trace.rows()
            if row["stage"] == "final"
        ]

        self.assertEqual(len(final), 1)
        self.assertEqual(
            final[0]["decision"],
            "included",
        )

    def test_final_excluded(self):
        self.assemble([
            self.rag(
                "A",
                "gradient " * 1000,
                9000,
            ),
        ])

        final = [
            row
            for row in self.trace.rows()
            if row["stage"] == "final"
        ]

        self.assertEqual(len(final), 1)
        self.assertEqual(
            final[0]["decision"],
            "excluded",
        )

    def test_trim_event(self):
        result = self.assemble([
            self.rag(
                "A",
                "gradient " * 200,
                10,
            ),
        ])

        removed = [
            row
            for row in self.trace.rows()
            if row["stage"] == "trim"
            and row["decision"] == "removed"
        ]

        self.assertEqual(len(removed), 1)

        self.assertEqual(
            removed[0]["reason"],
            "template_overflow",
        )

        self.assertLess(
            removed[0]["remaining_tokens"],
            0,
        )

        self.assertNotIn(
            "A",
            result.selected_ids,
        )

    def test_redistribution_event(self):
        result = self.assemble([
            self.rag(
                "A",
                "gradient " * 30,
                270,
            ),
            self.rag(
                "B",
                "learning " * 30,
                270,
            ),
            self.history(
                "H",
                "x" * 1000,
                1000,
            ),
        ])

        redistributed = [
            row
            for row in self.trace.rows()
            if row["reason"] == "redistributed"
        ]

        self.assertEqual(
            len(redistributed),
            1,
        )

        self.assertEqual(
            tuple(redistributed[0]["item_ids"]),
            result.redistributed_ids,
        )

        self.assertEqual(
            result.redistribution_rounds,
            1,
        )

    def test_redistribution_overflow_event(self):
        self.assemble([
            self.rag(
                "A",
                "gradient " * 200,
                10,
            ),
        ])

        rejected = [
            row
            for row in self.trace.rows()
            if row["stage"] == "redistribution"
            and row["reason"] == "template_overflow"
        ]

        self.assertGreaterEqual(
            len(rejected),
            1,
        )

    def test_final_events_match_result(self):
        result = self.assemble([
            self.rag("A", "gradient", 8),
            self.rag("B", "gradient", 8),
            self.rag("C", "learning", 8),
        ])

        included = {
            item_id
            for row in self.trace.rows()
            if row["stage"] == "final"
            and row["decision"] == "included"
            for item_id in row["item_ids"]
        }

        excluded = {
            item_id
            for row in self.trace.rows()
            if row["stage"] == "final"
            and row["decision"] == "excluded"
            for item_id in row["item_ids"]
        }

        self.assertEqual(
            included,
            set(result.selected_ids),
        )

        self.assertEqual(
            excluded,
            set(result.excluded_ids),
        )

    def test_trace_does_not_change_result(self):
        items = [
            self.rag("A", "gradient", 8),
            self.rag("B", "learning", 8),
            self.rag("C", "gradient", 8),
        ]

        without_trace = self.assembler.assemble(
            system_prompt="Assistant",
            query="gradient learning",
            items=items,
        )

        with_trace = self.assemble(items)

        self.assertEqual(
            without_trace,
            with_trace,
        )

    def test_no_private_content(self):
        result = self.assemble([
            self.rag(
                "A",
                "PRIVATE_DOCUMENT_CONTENT",
                24,
            ),
        ])

        serialized = json.dumps({
            "rows": self.trace.rows(),
            "trace": self.trace.summary(),
            "assembly": assembly_summary(result),
        })

        self.assertNotIn(
            "PRIVATE_DOCUMENT_CONTENT",
            serialized,
        )

        self.assertNotIn(
            "gradient learning",
            serialized,
        )

    def test_overflow_closes_timer(self):
        with self.assertRaises(ContextOverflowError):
            self.assemble([
                self.rag(
                    "A",
                    "gradient " * 1000,
                    9000,
                    required=True,
                ),
            ])

        self.assertIn(
            "mandatory",
            self.trace.timings_ms,
        )

        self.assertEqual(
            self.trace._stage_starts,
            {},
        )

    def test_summary_mode(self):
        trace = ContextTrace(
            detailed=False,
        )

        result = self.assembler.assemble(
            system_prompt="Assistant",
            query="gradient learning",
            items=[
                self.rag("A", "gradient", 8),
            ],
            trace=trace,
        )

        self.assertEqual(trace.rows(), [])

        self.assertEqual(
            trace.counters[
                "final.included.final_selection"
            ],
            1,
        )

        self.assertEqual(
            result.selected_ids,
            ("A",),
        )


if __name__ == "__main__":
    unittest.main()
