"""Структурированные события чата без текста запроса, документов и профиля."""

import json
import os
from time import perf_counter
from uuid import uuid4

from gpthub.observability.retrieval_trace import chunk_rows, score_value


class RequestLog:
    def __init__(self, query, *, user_id=None):
        self.request_id = uuid4().hex
        self.query_chars = len(query)
        self.mode = "chat"
        self.trace = os.getenv("RAG_TRACE", "off").strip().lower()
        # В общем API детализация разрешена только для одного проверенного аккаунта.
        # Локальная CLI работает без учётных записей.
        if user_id is not None and os.getenv("RAG_TRACE_USER_ID", "").strip() != str(user_id):
            self.trace = "off"
        self.filenames = os.getenv("RAG_TRACE_FILENAMES", "0") == "1"
        self.started = perf_counter()
        self.generation_start = None
        self.finished = False
        self.accepted = False
        self.sent = False
        self.rows = []
        self.summary = {
            "decision": None, "top_k": 0, "candidate_count": 0,
            "selected_chunks": 0, "included_chunks": 0,
            "built_fragments": 0, "built_context_tokens": 0,
        }

    def record_decision(self, mode, reason, **details):
        self.mode = mode
        if "decision_score" in details:
            details["decision_score"] = score_value(details["decision_score"])
        self.summary.update(decision=reason, **details)

    def record_search(self, result, top_k):
        self.mode = result.retrieval_mode
        built = result.context_result
        # В локальном RRF остаются исходные баллы разных веток поиска.
        score_kind = {
            "dense": "cosine", "bm25": "bm25",
            "hybrid": "qdrant_rrf", "rrf": "branch_score",
        }.get(self.mode)
        self.summary.update(
            requested_mode=result.requested_mode, selected_mode=self.mode,
            route_reason=result.route_reason, fallback=result.fallback,
            score_kind=score_kind, reranker_applied=result.reranker_applied,
            top_k=top_k, candidate_count=len(result.candidates),
            selected_chunks=len(result.reranked),
            built_fragments=len(result.references),
            built_context_tokens=result.token_count if result.context else 0,
            timings_ms={k: round(v * 1000, 3) for k, v in result.timings.items()},
        )
        if built is not None:
            self.summary.update(
                token_budget=built.token_budget, included_chunks=built.included_candidates,
                unique_documents=len({s.document_id for f in built.fragments for s in f.sources}),
                invalid=built.invalid_count, budget_skipped=built.budget_skipped,
                near_duplicate_skipped=built.near_duplicate_skipped,
                overlap_merges=built.overlap_merges, expanded_parents=built.expanded_parents,
                exact_duplicates_removed=built.exact_duplicates_removed,
            )
        if self.trace in ("sources", "candidates"):
            self.rows = list(chunk_rows(
                result, all_candidates=self.trace == "candidates", filenames=self.filenames,
            ))

    def start_generation(self, mode=None):
        if mode:
            self.mode = mode
        self.generation_start = perf_counter()

    def mark_accepted(self, *, with_context):
        """Получен HTTP 2xx. Это не доказывает использование источника моделью."""
        self.accepted = True
        self.sent = bool(with_context)

    def _emit(self, event, **fields):
        record = {"event": event, "request_id": self.request_id, **fields}
        print(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
              flush=True)

    def finish(self, reason):
        if self.finished:
            return
        self.finished = True
        now = perf_counter()
        generation_ms = (now - self.generation_start) * 1000 if self.generation_start else 0
        for row in self.rows:
            self._emit("rag.chunk", **row, sent=self.sent and row["label"] is not None)
        self._emit(
            "chat.finished", mode=self.mode, query_chars=self.query_chars,
            **self.summary, upstream_accepted=self.accepted,
            sent_fragments=self.summary["built_fragments"] if self.sent else 0,
            context_tokens=self.summary["built_context_tokens"] if self.sent else 0,
            generation_ms=round(generation_ms, 3), total_ms=round((now - self.started) * 1000, 3),
            finish_reason=reason,
        )
