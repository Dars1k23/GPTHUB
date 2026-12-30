import json
import unittest

from gpthub.chat.context_selector import (
    ContextItem,
    group_items,
)

from gpthub.chat.context_assembler import (
    AssembledContext,
)

from gpthub.observability.context_trace import (
    ContextTrace,
    assembly_summary,
    safe_score,
)


class ContextTraceTests(unittest.TestCase):
    def setUp(self):
        self.group = group_items(
            [
                ContextItem(
                    id="A",
                    source="rag",
                    content="PRIVATE_DOCUMENT_CONTENT",
                    token_count=100,
                    relevance=0.9,
                    metadata={
                        "filename": "private.pdf",
                    },
                )
            ]
        )[0]

    def record(self, trace):
        trace.record(
            group=self.group,
            stage="initial",
            decision="selected",
            reason="highest_utility",
            novelty=0.7,
            redundancy=0.2,
            utility=0.05,
            remaining_tokens=500,
        )

    def test_summary_mode(self):
        trace = ContextTrace()

        self.record(trace)

        self.assertEqual(trace.rows(), [])

        self.assertEqual(
            trace.counters["initial.selected.highest_utility"],
            1,
        )

    def test_detailed_mode(self):
        trace = ContextTrace(detailed=True)

        self.record(trace)

        row = trace.rows()[0]

        self.assertEqual(row["item_ids"], ["A"])
        self.assertEqual(row["source"], "rag")
        self.assertEqual(row["estimated_tokens"], 100)
        self.assertAlmostEqual(row["utility"], 0.05)

    def test_event_limit(self):
        trace = ContextTrace(
            detailed=True,
            max_events=2,
        )

        for _ in range(5):
            self.record(trace)

        self.assertEqual(len(trace.rows()), 2)
        self.assertEqual(trace.dropped_events, 3)

        self.assertEqual(
            trace.counters["initial.selected.highest_utility"],
            5,
        )

    def test_zero_event_limit(self):
        trace = ContextTrace(
            detailed=True,
            max_events=0,
        )

        self.record(trace)

        self.assertEqual(trace.rows(), [])
        self.assertEqual(trace.dropped_events, 1)

    def test_event_sequence(self):
        trace = ContextTrace(detailed=True)

        self.record(trace)
        self.record(trace)

        self.assertEqual(
            [row["sequence"] for row in trace.rows()],
            [1, 2],
        )

    def test_no_private_content(self):
        trace = ContextTrace(detailed=True)

        self.record(trace)

        serialized = json.dumps(trace.rows())

        self.assertNotIn(
            "PRIVATE_DOCUMENT_CONTENT",
            serialized,
        )

        self.assertNotIn(
            "private.pdf",
            serialized,
        )

    def test_safe_score(self):
        self.assertIsNone(safe_score(float("nan")))
        self.assertIsNone(safe_score(float("inf")))
        self.assertIsNone(safe_score(None))

        self.assertEqual(safe_score(0.5), 0.5)

    def test_stage_timing(self):
        trace = ContextTrace()

        trace.start_stage("selection")
        trace.finish_stage("selection")

        self.assertGreaterEqual(
            trace.timings_ms["selection"],
            0,
        )

    def test_repeated_stage_timing(self):
        trace = ContextTrace()

        trace.start_stage("selection")
        trace.finish_stage("selection")

        first = trace.timings_ms["selection"]

        trace.start_stage("selection")
        trace.finish_stage("selection")

        self.assertGreaterEqual(
            trace.timings_ms["selection"],
            first,
        )

    def test_invalid_stage_finish(self):
        trace = ContextTrace()

        with self.assertRaises(ValueError):
            trace.finish_stage("unknown")

    def test_duplicate_stage_start(self):
        trace = ContextTrace()

        trace.start_stage("selection")

        with self.assertRaises(ValueError):
            trace.start_stage("selection")

    def test_invalid_event_limit(self):
        with self.assertRaises(ValueError):
            ContextTrace(max_events=-1)

    def test_json_serialization(self):
        trace = ContextTrace(detailed=True)

        self.record(trace)

        json.dumps(
            trace.rows(),
            allow_nan=False,
        )

        json.dumps(
            trace.summary(),
            allow_nan=False,
        )

    def test_assembly_summary(self):
        result = AssembledContext(
            messages=[
                {
                    "role": "user",
                    "content": "PRIVATE_QUERY",
                }
            ],
            token_count=500,
            token_budget=750,
            allocation={"rag": 400},
            selected_ids=("A", "B"),
            excluded_ids=("C",),
            references={"S1": "A"},
            source_usage={"rag": 300},
            mandatory_tokens=100,
            initial_token_count=400,
            redistribution_rounds=1,
            redistributed_ids=("B",),
        )

        summary = assembly_summary(result)

        self.assertEqual(summary["used_tokens"], 500)
        self.assertEqual(summary["remaining_tokens"], 250)
        self.assertEqual(summary["candidate_items"], 3)
        self.assertEqual(summary["selected_items"], 2)
        self.assertEqual(summary["excluded_items"], 1)
        self.assertEqual(summary["redistributed_items"], 1)

        self.assertNotIn(
            "PRIVATE_QUERY",
            json.dumps(summary),
        )


if __name__ == "__main__":
    unittest.main()
