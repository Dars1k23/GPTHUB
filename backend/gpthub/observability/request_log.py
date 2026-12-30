"""Structured request diagnostics without private content."""

import json
import os

from time import perf_counter
from uuid import uuid4

from gpthub.observability.retrieval_trace import (
    chunk_rows,
    score_value,
)

from gpthub.observability.context_trace import (
    ContextTrace,
    assembly_summary,
)


class RequestLog:
    def __init__(self, query, *, user_id=None):

        self.request_id = uuid4().hex
        self.query_chars = len(query)
        self.mode = "chat"
        self.sent_original_labels = None
        self.label_map = None
        self.input_tokens = None
        self.sent_context_tokens = None

        # -------------------------------------------------
        # Trace configuration
        # -------------------------------------------------

        self.trace = (
            os.getenv(
                "RAG_TRACE",
                "off",
            )
            .strip()
            .lower()
        )

        self.context_trace_mode = (
            os.getenv(
                "CONTEXT_TRACE",
                "summary",
            )
            .strip()
            .lower()
        )

        if self.trace not in (
            "off",
            "sources",
            "candidates",
        ):
            self.trace = "off"

        if self.context_trace_mode not in (
            "off",
            "summary",
            "detailed",
        ):
            self.context_trace_mode = "off"

        allowed_user = os.getenv(
            "RAG_TRACE_USER_ID",
            "",
        ).strip()

        detailed_allowed = user_id is None or allowed_user == str(user_id)

        if not detailed_allowed:
            self.trace = "off"

            if self.context_trace_mode == "detailed":
                self.context_trace_mode = "summary"

        self.filenames = (
            detailed_allowed
            and os.getenv(
                "RAG_TRACE_FILENAMES",
                "0",
            )
            == "1"
        )

        # -------------------------------------------------
        # Request lifecycle
        # -------------------------------------------------

        self.started = perf_counter()

        self.generation_start = None

        self.finished = False
        self.accepted = False
        self.sent = False

        # -------------------------------------------------
        # Retrieval diagnostics
        # -------------------------------------------------

        self.rows = []

        self.summary = {
            "decision": None,
            "top_k": 0,
            "candidate_count": 0,
            "selected_chunks": 0,
            "included_chunks": 0,
            "built_fragments": 0,
            "built_context_tokens": 0,
        }

        # -------------------------------------------------
        # Context diagnostics
        # -------------------------------------------------

        self.context_trace = None

        self.context_summary = None
        self.context_rows = []

    # =====================================================
    # Retrieval diagnostics
    # =====================================================

    def record_decision(
        self,
        mode,
        reason,
        **details,
    ):
        self.mode = mode

        if "decision_score" in details:
            details["decision_score"] = score_value(details["decision_score"])

        self.summary.update(
            decision=reason,
            **details,
        )

    def record_search(
        self,
        result,
        top_k,
    ):
        self.mode = result.retrieval_mode

        built = result.context_result

        score_kind = {
            "dense": "cosine",
            "bm25": "bm25",
            "hybrid": "qdrant_rrf",
            "rrf": "branch_score",
        }.get(self.mode)

        self.summary.update(
            requested_mode=result.requested_mode,
            selected_mode=self.mode,
            route_reason=result.route_reason,
            fallback=result.fallback,
            score_kind=score_kind,
            reranker_applied=result.reranker_applied,
            top_k=top_k,
            candidate_count=len(result.candidates),
            selected_chunks=len(result.reranked),
            built_fragments=len(result.references),
            built_context_tokens=(result.token_count if result.context else 0),
            timings_ms={
                key: round(value * 1000, 3) for key, value in result.timings.items()
            },
        )

        if built is not None:
            self.summary.update(
                token_budget=built.token_budget,
                included_chunks=built.included_candidates,
                unique_documents=len(
                    {
                        source.document_id
                        for fragment in built.fragments
                        for source in fragment.sources
                    }
                ),
                invalid=built.invalid_count,
                budget_skipped=built.budget_skipped,
                near_duplicate_skipped=(built.near_duplicate_skipped),
                overlap_merges=built.overlap_merges,
                expanded_parents=built.expanded_parents,
                exact_duplicates_removed=(built.exact_duplicates_removed),
            )

        self.rows = []

        if self.trace in (
            "sources",
            "candidates",
        ):
            self.rows = list(
                chunk_rows(
                    result,
                    all_candidates=(self.trace == "candidates"),
                    filenames=self.filenames,
                )
            )

    # =====================================================
    # Context diagnostics
    # =====================================================

    def create_context_trace(
        self,
    ) -> ContextTrace | None:

        if self.context_trace_mode == "off":
            return None

        if self.context_trace is not None:
            raise RuntimeError("Context trace already created")

        self.context_trace = ContextTrace(
            detailed=(self.context_trace_mode == "detailed"),
        )

        return self.context_trace

    def record_context(self, result, *, label_map=None):
        # Связь с rag.chunk нужна даже при отключении событий context.*.
        self.label_map = None if label_map is None else dict(label_map)
        self.input_tokens = result.token_count

        if self.context_trace_mode == "off":
            return

        self.context_summary = assembly_summary(result)

        if self.context_trace is not None:
            self.context_summary["trace"] = self.context_trace.summary()

            if self.context_trace_mode == "detailed":
                self.context_rows = self.context_trace.rows()

            # Release the trace after taking a snapshot.
            self.context_trace = None

    # =====================================================
    # Generation lifecycle
    # =====================================================

    def record_usage(self, result):
        """Берём из финального ответа только числовые счётчики провайдера."""
        for field in ("prompt_eval_count", "eval_count"):
            value = result.get(field)
            if type(value) is int and value >= 0:
                self.summary["ollama_" + field] = value
        reported = self.summary.get("ollama_prompt_eval_count")
        if reported is not None and self.input_tokens is not None:
            self.summary["prompt_token_delta"] = reported - self.input_tokens

    def start_generation(self, mode=None):

        if mode:
            self.mode = mode

        self.generation_start = perf_counter()

    def mark_accepted(
        self,
        *,
        with_context,
        original_labels=None,
        sent_context_tokens=None,
    ):
        self.accepted = True
        self.sent = bool(with_context)

        self.sent_original_labels = (
            None if original_labels is None else set(original_labels)
        )

        self.sent_context_tokens = sent_context_tokens

    # =====================================================
    # JSON event output
    # =====================================================

    def _emit(self, event, **fields):

        record = {
            "event": event,
            "request_id": self.request_id,
            **fields,
        }

        print(
            json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ),
            flush=True,
        )

    def finish(self, reason):

        if self.finished:
            return

        self.finished = True

        now = perf_counter()

        generation_ms = (
            (now - self.generation_start) * 1000
            if self.generation_start is not None
            else 0
        )

        # -------------------------------------------------
        # Retrieval events
        # -------------------------------------------------

        for row in self.rows:
            label = row["label"]

            sent = (
                self.sent
                and label is not None
                and (
                    self.sent_original_labels is None
                    or label in self.sent_original_labels
                )
            )

            # Без сборки у CLI нумерация не меняется. При отказе API
            # до сборки у кандидата есть только исходная метка поиска.
            final_label = (
                self.label_map.get(label) if self.label_map is not None
                else label if sent else None
            )
            self._emit(
                "rag.chunk",
                **row,
                prompt_label=final_label,
                sent=sent,
            )

        # -------------------------------------------------
        # Context events
        # -------------------------------------------------

        for row in self.context_rows:
            self._emit(
                "context.decision",
                **row,
            )

        if self.context_summary is not None:
            self._emit(
                "context.assembled",
                **self.context_summary,
            )

        elif self.context_trace is not None:
            # Assembly started but did not produce
            # a successful result.

            if self.context_trace_mode == "detailed":
                for row in self.context_trace.rows():
                    self._emit(
                        "context.decision",
                        **row,
                    )

            self._emit(
                "context.incomplete",
                trace=self.context_trace.summary(),
            )

        # -------------------------------------------------
        # Request summary
        # -------------------------------------------------

        context_fields = {}

        if self.context_summary is not None:
            context_fields = {
                "assembled_input_tokens": (self.context_summary["used_tokens"]),
                "assembled_input_budget": (self.context_summary["input_budget"]),
                "assembled_selected_items": (self.context_summary["selected_items"]),
                "assembled_excluded_items": (self.context_summary["excluded_items"]),
            }

        sent_fragments = 0
        context_tokens = 0

        if self.sent:
            sent_fragments = (
                self.summary["built_fragments"]
                if self.sent_original_labels is None
                else len(self.sent_original_labels)
            )

            context_tokens = (
                self.summary["built_context_tokens"]
                if self.sent_context_tokens is None
                else self.sent_context_tokens
            )

        self._emit(
            "chat.finished",
            mode=self.mode,
            query_chars=self.query_chars,
            **self.summary,
            **context_fields,
            upstream_accepted=self.accepted,
            sent_fragments=sent_fragments,
            context_tokens=context_tokens,
            generation_ms=round(
                generation_ms,
                3,
            ),
            total_ms=round(
                (now - self.started) * 1000,
                3,
            ),
            finish_reason=reason,
        )

        # Release diagnostic data.

        self.context_trace = None
        self.context_rows.clear()
        self.rows.clear()
