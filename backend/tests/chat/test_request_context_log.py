import io
import json
import os
import unittest

from contextlib import redirect_stdout
from unittest.mock import patch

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

from gpthub.observability.request_log import (
    RequestLog,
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
        count = sum(len(message["content"]) + 4 for message in messages)

        if add_generation_prompt:
            count += 3

        return list(range(count))


class RequestContextLogTests(unittest.TestCase):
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

    def create_log(
        self,
        mode="detailed",
        user_id="allowed",
    ):
        with patch.dict(
            os.environ,
            {
                "CONTEXT_TRACE": mode,
                "RAG_TRACE": "candidates",
                "RAG_TRACE_USER_ID": "allowed",
                "RAG_TRACE_FILENAMES": "0",
            },
            clear=True,
        ):
            return RequestLog(
                "PRIVATE_QUERY",
                user_id=user_id,
            )

    def assemble(self, log):

        trace = log.create_context_trace()

        result = self.assembler.assemble(
            system_prompt="PRIVATE_SYSTEM_PROMPT",
            query="PRIVATE_QUERY",
            items=[
                ContextItem(
                    id="A",
                    source="rag",
                    content="PRIVATE_DOCUMENT",
                    token_count=16,
                    relevance=0.9,
                ),
            ],
            trace=trace,
        )

        log.record_context(result)

        return result

    @staticmethod
    def finish(log, reason="stop"):

        output = io.StringIO()

        with redirect_stdout(output):
            log.finish(reason)

        return [json.loads(line) for line in output.getvalue().splitlines()]

    def test_detailed_events(self):

        log = self.create_log()

        self.assemble(log)

        events = self.finish(log)

        names = [event["event"] for event in events]

        self.assertIn(
            "context.decision",
            names,
        )

        self.assertIn(
            "context.assembled",
            names,
        )

        self.assertEqual(
            names[-1],
            "chat.finished",
        )

    def test_summary_mode(self):

        log = self.create_log(
            mode="summary",
        )

        self.assemble(log)

        events = self.finish(log)

        self.assertEqual(
            [event["event"] for event in events],
            [
                "context.assembled",
                "chat.finished",
            ],
        )

    def test_off_mode(self):

        log = self.create_log(
            mode="off",
        )

        self.assemble(log)

        events = self.finish(log)

        self.assertEqual(
            [event["event"] for event in events],
            ["chat.finished"],
        )

    def test_unauthorized_account(self):

        log = self.create_log(
            user_id="other",
        )

        self.assertEqual(
            log.trace,
            "off",
        )

        self.assertEqual(
            log.context_trace_mode,
            "summary",
        )

        self.assemble(log)

        events = self.finish(log)

        self.assertNotIn(
            "context.decision",
            [event["event"] for event in events],
        )

    def test_local_cli(self):

        log = self.create_log(
            user_id=None,
        )

        trace = log.create_context_trace()

        self.assertTrue(trace.detailed)

    def test_shared_request_id(self):

        log = self.create_log()

        self.assemble(log)

        events = self.finish(log)

        self.assertEqual(
            {event["request_id"] for event in events},
            {log.request_id},
        )

    def test_private_content_not_logged(self):

        log = self.create_log()

        self.assemble(log)

        events = self.finish(log)

        serialized = json.dumps(events)

        for private_value in (
            "PRIVATE_QUERY",
            "PRIVATE_SYSTEM_PROMPT",
            "PRIVATE_DOCUMENT",
        ):
            self.assertNotIn(
                private_value,
                serialized,
            )

    def test_final_token_statistics(self):

        log = self.create_log()

        result = self.assemble(log)

        events = self.finish(log)

        finished = events[-1]

        self.assertEqual(
            finished["assembled_input_tokens"],
            result.token_count,
        )

        self.assertEqual(
            finished["assembled_input_budget"],
            result.token_budget,
        )

        self.assertEqual(
            finished["assembled_selected_items"],
            len(result.selected_ids),
        )

    def test_finish_is_idempotent(self):

        log = self.create_log()

        self.assemble(log)

        first = self.finish(log)
        second = self.finish(log)

        self.assertTrue(first)

        self.assertEqual(
            second,
            [],
        )

    def test_incomplete_assembly(self):

        log = self.create_log()

        trace = log.create_context_trace()

        with self.assertRaises(ContextOverflowError):
            self.assembler.assemble(
                system_prompt="x" * 1000,
                query="query",
                items=[],
                trace=trace,
            )

        events = self.finish(
            log,
            reason="context_overflow",
        )

        names = [event["event"] for event in events]

        self.assertIn(
            "context.incomplete",
            names,
        )

        self.assertNotIn(
            "context.assembled",
            names,
        )

    def test_trace_snapshot(self):

        log = self.create_log()

        self.assemble(log)

        self.assertIsNone(log.context_trace)

        self.assertIsNotNone(log.context_summary)

        self.assertTrue(log.context_rows)

    def test_invalid_mode(self):

        log = self.create_log(
            mode="unknown",
        )

        self.assertEqual(
            log.context_trace_mode,
            "off",
        )

    def test_duplicate_active_trace(self):

        log = self.create_log()

        log.create_context_trace()

        with self.assertRaises(RuntimeError):
            log.create_context_trace()


if __name__ == "__main__":
    unittest.main()
