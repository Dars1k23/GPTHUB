"""Проверки рангов, склейки, исключений, ограничений журнала и кэша."""

import io
import json
import os
import tempfile
import unittest
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from gpthub.chat.retrieval_policy import chat_context, RetrievalPolicyConfig
from gpthub.chat.user_indexes import ActiveIndex, UserIndexes
from gpthub.observability.request_log import RequestLog
from gpthub.rag.engine import RAGEngine, RetrievalResult
from gpthub.rag.retrieval.results import RerankedResult
from tests.rag.test_context_builder import builder, candidate, parent
from tests.rag.test_index_state import engine


def point(text, key, score=0.8, **fields):
    p = candidate(text, id=key, **fields).point
    p.score = score
    return p


def search_engine(points, **options):
    rag = RAGEngine(Mock(dimension=2), Mock(), Mock(dimension=2), None, builder(**options))
    rag.documents["doc"] = object()
    rag.retrieve = Mock(return_value=RetrievalResult(
        points, "dense", "dense", "semantic_default", False, {"total": 0.001},
    ))
    return rag


def make_log(level="candidates", filenames=False, user_id=None):
    with patch.dict(os.environ, {
        "RAG_TRACE": level, "RAG_TRACE_FILENAMES": str(int(filenames)), "RAG_TRACE_USER_ID": "",
    }):
        return RequestLog("PRIVATE_QUESTION", user_id=user_id)


def finish(log):
    output = io.StringIO()
    with redirect_stdout(output):
        log.finish("stop")
        log.finish("error")
    events = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [r["event"] for r in events].count("chat.finished") == 1
    return events


class TraceTests(unittest.TestCase):
    def test_budget_skips_the_highest_score(self):
        rag = search_engine([
            point("x" * 500, "big", 0.99),
            point("small", "weak", 0.15),
            point(" ", "invalid"),
            point("extra", "outside"),
        ], max_context_tokens=100)
        log = make_log()
        self.assertEqual(chat_context(rag, "Вопрос", [], log=log,
                                      config=RetrievalPolicyConfig(top_k=3)), ("", "chat"))
        *rows, summary = finish(log)
        self.assertEqual([r["status"] for r in rows], ["budget", "included", "invalid", "not_selected"])
        self.assertEqual(summary["decision_score"], 0.15)
        self.assertEqual(summary["decision"], "below_threshold")
        self.assertEqual(summary["candidate_count"], 4)
        self.assertEqual(summary["selected_chunks"], 3)
        self.assertEqual(summary["included_chunks"], 1)
        self.assertEqual(summary["sent_fragments"], 0)
        self.assertEqual(summary["budget_skipped"], 1)
        self.assertEqual(summary["invalid"], 1)
        self.assertTrue(all(r["reranker_score"] is None for r in rows))

    def test_merge_and_duplicate_keep_all_origins(self):
        rag = search_engine([
            point("abcde", "a", start=0), point("defgh", "b", start=3),
            point("abcdefgh", "c", doc="copy", start=20),
        ])
        log = make_log("sources")
        context, _ = chat_context(rag, "Вопрос", [], log=log)
        self.assertEqual(context.count("[S1]"), 1)
        *rows, summary = finish(log)
        self.assertEqual(summary["overlap_merges"], 1)
        self.assertEqual(summary["exact_duplicates_removed"], 1)
        self.assertEqual(summary["unique_documents"], 2)
        self.assertEqual(summary["included_chunks"], 3)
        self.assertEqual(summary["built_fragments"], 1)
        self.assertEqual([r["label"] for r in rows], ["S1"] * 3)
        self.assertEqual([r["merged"] for r in rows], [True, True, False])
        self.assertEqual([r["exact_duplicate"] for r in rows], [False, False, True])
        self.assertEqual(rows[1]["fragment_start"], 3)
        self.assertEqual(rows[2]["header_document_id"], "doc")
        self.assertEqual(rows[2]["source_start"], 20)

    def test_parent_preserves_match_positions(self):
        rag = search_engine([point("cde", "child", start=2, parent_id="p")])
        rag.parents["p"] = parent("abcdefgh")
        log = make_log()
        chat_context(rag, "Вопрос", [], log=log)
        row, summary = finish(log)
        self.assertEqual(summary["expanded_parents"], 1)
        self.assertEqual((row["chunk_id"], row["source_chunk_id"]), ("child", "p"))
        self.assertEqual((row["start"], row["end"]), (2, 5))
        self.assertEqual((row["source_start"], row["source_end"]), (0, 8))

    def test_reranker_order_and_sources_only(self):
        p = point("one", "a")
        q = point("two", "b", 0.5)
        rag = search_engine([p, q])
        rag.reranker = Mock()
        rag.reranker.rerank.return_value = [RerankedResult(q, 0.5, 0.93, 2, 1)]
        log = make_log("sources")
        chat_context(rag, "Вопрос", [], log=log)
        row, summary = finish(log)
        self.assertTrue(summary["reranker_applied"])
        self.assertEqual((row["chunk_id"], row["original_rank"], row["rank"]), ("b", 2, 1))
        self.assertEqual(row["reranker_score"], 0.93)

    def test_similar_prose_excluded(self):
        rag = search_engine([point("alpha beta gamma delta", "a"),
                             point("alpha beta gamma delta zeta", "b")],
                            near_duplicate_threshold=0.7, min_shingles=1, shingle_size=1)
        log = make_log()
        chat_context(rag, "Вопрос", [], log=log)
        _, row, summary = finish(log)
        self.assertEqual(row["status"], "near_duplicate")
        self.assertEqual(summary["near_duplicate_skipped"], 1)

    def test_no_raw_metadata_or_text(self):
        p = point("PRIVATE_BODY", "a", file="/private/path/notes.txt")
        p.payload["metadata"]["extra"] = "PRIVATE_META"
        rag = search_engine([p])
        for log in (make_log("off"), make_log("typo"), make_log(user_id=uuid4())):
            chat_context(rag, "Вопрос", [], log=log)
            summary, = finish(log)
            self.assertNotIn("notes.txt", str(summary))
            self.assertNotIn("chunk_id", summary)
        for enabled in (False, True):
            log = make_log(filenames=enabled)
            chat_context(rag, "Вопрос", [], log=log)
            row, summary = finish(log)
            self.assertEqual(row.get("filename"), "notes.txt" if enabled else None)
            self.assertNotIn("/private/", str(row))
            self.assertNotIn("PRIVATE_", str((row, summary)))

    def test_actual_dense_fallback(self):
        with tempfile.TemporaryDirectory() as tmp, engine(Path(tmp)) as rag:
            path = Path(tmp) / "notes.txt"
            path.write_text("ALPHA_538")
            rag.index_file(path)
            rag.embedding_model.embed_query = lambda query: [1., 0.]
            for mode, requested in (("router", "bm25"), ("hybrid", "hybrid")):
                log = make_log()
                log.record_search(rag.search("UNSEEN_IDENTIFIER", mode=mode), 10)
                row, summary = finish(log)
                self.assertEqual(summary["requested_mode"], requested)
                self.assertEqual(summary["selected_mode"], "dense")
                self.assertTrue(summary["fallback"])
                self.assertEqual(summary["score_kind"], "cosine")
                self.assertAlmostEqual(row["retrieval_score"], 1.)

    def test_reopen_evicted_index_and_keep_attachment_scope(self):
        rag = search_engine([])
        uid = uuid4()
        indexes = UserIndexes.__new__(UserIndexes)
        indexes.root = Path("corpus")
        indexes.active = OrderedDict()
        active = ActiveIndex(ExitStack(), rag, {Path("other"): (1, Future())})
        indexes._open = Mock(return_value=active)
        log = make_log()
        self.assertEqual(indexes.search(uid, "Вопрос", [], ["doc"], log), ("", "no_match"))
        indexes._open.assert_called_once_with(uid, indexes.root / str(uid))
        self.assertEqual(rag.retrieve.call_args.kwargs["document_id"], ["doc"])
        self.assertEqual(finish(log)[-1]["decision"], "no_results")
        log = make_log()
        self.assertEqual(indexes.search(uid, "В документах", [], [], log), ("", "indexing"))
        self.assertEqual(finish(log)[-1]["decision"], "indexing_in_progress")
