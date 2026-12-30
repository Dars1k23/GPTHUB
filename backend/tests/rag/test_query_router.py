"""Проверки выбора поиска, фильтров и сборки контекста без загрузки моделей."""
from pathlib import Path
from types import SimpleNamespace
import unittest

from gpthub.rag.retrieval.router import QueryRouter
from gpthub.rag.engine import RAGEngine, RAGConfig
from gpthub.rag.models import Document
from gpthub.rag.context_builder import ContextBuilder


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.router = QueryRouter()

    def test_semantic_intent(self):
        for q in ["Почему переобучаются нейросети?", "Как работает torch.nn.Linear?",
                  "Что делает get_embedding_dimension?", "Объясни `model.eval()`",
                  "Чем MLE отличается от MAP?", "BM25", "Найди информацию о BERT",
                  "Explain CUDA_ERROR_OUT_OF_MEMORY", "How does LayerNorm work?",
                  "Покажи как работает torch.nn.Linear", "Найди объяснение get_embedding_dimension"]:
            with self.subTest(q=q):
                self.assertEqual(self.router.route(q).mode, "dense")

    def test_exact_intent(self):
        for q in ["calculate_mean", "CUDA_ERROR_OUT_OF_MEMORY", "embeddings.py",
                  "Найди функцию calculate_mean", "Найди упоминание `torch.nn.Linear`",
                  "Найди точную цитату «Hello world»", '"literal text"', "find file config.yaml",
                  "locate get_embedding_dimension", "model.eval()"]:
            with self.subTest(q=q):
                self.assertEqual(self.router.route(q).mode, "bm25")

    def test_lazy_branches_and_fallback(self):
        calls = []
        def dense():
            calls.append("dense")
            return ["d"]
        def sparse():
            calls.append("bm25")
            return ["s"]
        r = self.router.retrieve("Как работает BM25?", dense=dense, bm25=sparse)
        self.assertEqual((r.points, calls), (["d"], ["dense"]))
        calls.clear()
        r = self.router.retrieve("calculate_mean", dense=dense, bm25=sparse)
        self.assertEqual((r.points, calls), (["s"], ["bm25"]))
        calls.clear()
        def empty():
            calls.append("bm25")
            return []
        r = self.router.retrieve("calculate_mean", dense=dense, bm25=empty)
        self.assertEqual((r.points, calls), (["d"], ["bm25", "dense"]))
        self.assertEqual((r.requested, r.selected, r.fallback), ("bm25", "dense", True))

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            self.router.route("  ")


def point(id, doc, score):
    return SimpleNamespace(id=id, score=score, payload={
        "document_id":doc, "text":"Example text",
        "metadata":{"source":"example.txt","start":0,"end":12},
        "index":0,
    })


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        calls = self.calls

        class Embed:
            dimension = 2
            model_name = "test-double"
            def embed_query(self, query):
                calls.append("dense_query")
                return [1, 0]

        class BM:
            vocabulary = {}
            def encode_query(self, query):
                calls.append("sparse_query")
                return ["sparse"]

        class Store:
            dimension = 2
            empty = False

            def __init__(self):
                # Значение only проверяет сохранение фильтра при переходе к dense.
                self.dense = [point("d", "doc1", .8), point("d-only", "only", .7)]
                self.sparse = [point("s", "doc2", 3.2)]
                self.hybrid = [point("h", "doc3", .5)]

            @staticmethod
            def select(points, document_id, top_k, **kwargs):
                ids = {document_id} if isinstance(document_id, str) else set(document_id)
                return [p for p in points if p.payload["document_id"] in ids][:top_k]

            def search_dense(self, vector, **kw):
                calls.append(("dense", kw))
                return self.select(self.dense, **kw)

            def search_sparse(self, vector, **kw):
                calls.append(("bm25", kw))
                return [] if self.empty else self.select(self.sparse, **kw)

            def search_hybrid(self, **kw):
                calls.append(("hybrid", kw))
                return self.select(self.hybrid, **kw)

            def count(self):
                return len(self.dense) + len(self.sparse) + len(self.hybrid)

        class Catalog:
            @staticmethod
            def recover(store):
                # Каталог и векторное хранилище содержат одни и те же версии.
                for p in [*store.dense, *store.sparse, *store.hybrid]:
                    doc_id = p.payload["document_id"]
                    path = Path(f"{doc_id}.txt")
                    doc = Document(doc_id, path.name, "txt", p.payload["text"], "test")
                    yield path, 1, doc, []

        self.store = Store()
        self.engine = RAGEngine(
            Embed(), BM(), self.store, None,
            ContextBuilder(token_counter=len), RAGConfig(), state=Catalog(),
        )

    def test_dense_is_default_and_filter_forwarded(self):
        r = self.engine.retrieve("Как работает attention?", document_id="doc1", top_k=7)
        self.assertEqual((r.requested_mode, r.selected_mode, r.fallback), ("dense","dense",False))
        self.assertEqual(r.timings["sparse_query"], 0)
        self.assertEqual(self.calls, ["dense_query", ("dense", {"top_k":7,"document_id":"doc1"})])

    def test_bm25_no_dense_computation(self):
        r = self.engine.retrieve("get_embedding_dimension")
        self.assertEqual(r.selected_mode, "bm25")
        self.assertEqual(r.timings["dense_query"], 0)
        self.assertEqual([x if isinstance(x,str) else x[0] for x in self.calls], ["sparse_query","bm25"])

    def test_fallback_is_not_mixing(self):
        self.store.empty = True
        r = self.engine.retrieve("get_embedding_dimension", document_id="only")
        self.assertTrue(r.fallback)
        self.assertEqual(r.selected_mode, "dense")
        self.assertEqual([p.id for p in r.points], ["d-only"])
        self.assertEqual([p.payload["document_id"] for p in r.points], ["only"])
        self.assertEqual([x if isinstance(x,str) else x[0] for x in self.calls],
                         ["sparse_query","bm25","dense_query","dense"])
        self.assertTrue(all(x[1]["document_id"]=="only" for x in self.calls if isinstance(x,tuple)))

    def test_explicit_and_legacy_modes(self):
        r = self.engine.retrieve("get_embedding_dimension", mode="dense")
        self.assertEqual(r.selected_mode, "dense")
        self.calls.clear()
        self.store.empty = True
        r = self.engine.retrieve("get_embedding_dimension", mode="bm25")
        self.assertEqual(r.points, [])
        self.assertFalse(r.fallback)
        self.assertNotIn("dense_query",self.calls)
        self.store.empty = False
        for mode in ["rrf","hybrid"]:
            self.calls.clear()
            r = self.engine.retrieve("query", mode=mode)
            self.assertEqual(r.selected_mode, mode)
            self.assertIn("dense_query", self.calls)
            self.assertIn("sparse_query", self.calls)

    def test_reranker_path(self):
        class Reranker:
            model_name = "test-double"
            def rerank(self, query, candidates, top_k, score_threshold):
                return [SimpleNamespace(point=p, retrieval_score=p.score,
                                        reranker_score=.5, rank=i, original_rank=i)
                        for i,p in enumerate(candidates[:top_k],1)]
        self.engine.reranker = Reranker()
        r = self.engine.search("Что такое RAG?")
        self.assertTrue(r.reranker_applied)
        self.assertEqual(r.retrieval_mode,"dense")
        self.assertIn("Example text",r.context)

    def test_no_reranker_context(self):
        result = self.engine.search("get_embedding_dimension", top_k=1)
        self.assertFalse(result.reranker_applied)
        self.assertEqual(result.retrieval_mode, "bm25")
        self.assertIn("Example text",result.context)

    def test_empty_scope_skips_all_searches(self):
        for scope in ([], "missing", ["missing"]):
            for mode in ("dense", "bm25", "rrf", "hybrid", "router"):
                with self.subTest(scope=scope, mode=mode):
                    result = self.engine.retrieve("calculate_mean", document_id=scope, mode=mode)
                    self.assertEqual(result.points, [])
                    self.assertEqual(result.reason, "no_active_documents")
                    self.assertFalse(result.fallback)
                    self.assertEqual(self.calls, [])

    def test_multiple_documents_are_intersected_before_search(self):
        scope = ["doc3", "doc1", "missing", "doc1"]
        for mode, expected in (("dense", ["d"]), ("bm25", []),
                               ("rrf", ["d"]), ("hybrid", ["h"])):
            with self.subTest(mode=mode):
                self.calls.clear()
                result = self.engine.retrieve("query", document_id=scope, mode=mode)
                self.assertEqual([p.id for p in result.points], expected)
                filters = [c[1]["document_id"] for c in self.calls if isinstance(c, tuple)]
                self.assertEqual(filters, [["doc1", "doc3"]] * (2 if mode == "rrf" else 1))
        self.assertEqual(scope, ["doc3", "doc1", "missing", "doc1"])

    def test_foreign_sparse_hit_does_not_prevent_fallback(self):
        # Даже если хранилище проигнорировало фильтр, чужой чанк не годится.
        self.store.search_sparse = lambda *a, **kw: [point("wrong", "doc2", 9.0)]
        result = self.engine.retrieve("calculate_mean", document_id="doc1")
        self.assertTrue(result.fallback)
        self.assertEqual(result.selected_mode, "dense")
        self.assertEqual([p.id for p in result.points], ["d"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            RAGConfig(search_mode="random")
        with self.assertRaises(ValueError):
            self.engine.retrieve("q", mode="random")
        with self.assertRaises(ValueError):
            self.engine.search("q", score_threshold=.5)
        self.assertIsNone(self.engine.stats()["reranker_model"])


if __name__ == "__main__":
    unittest.main()
