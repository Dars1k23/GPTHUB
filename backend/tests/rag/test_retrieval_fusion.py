import json
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from gpthub.rag.retrieval.fusion import rank_documents, rank_point_documents, select_chunks
from benchmarks import calibrate


@dataclass
class Point:
    id: str
    payload: dict
    score: float = 0.1


def point(chunk, document):
    return Point(chunk, {"document_id": document})


class FusionTests(unittest.TestCase):
    def test_duplicates_do_not_buy_votes(self):
        a = rank_documents(["A", "A", "B", "C"], ["C", "B"], dense_weight=.65)
        b = rank_documents(["A", "B", "C"], ["C", "B"], dense_weight=.65)
        self.assertEqual(a, b)

    def test_formula_and_order(self):
        ranks = rank_documents(["a", "b"], ["b", "c"], dense_weight=.65, rrf_k=10)
        self.assertEqual([r.document_id for r in ranks], ["b", "a", "c"])
        self.assertAlmostEqual(ranks[0].score, .65 / 12 + .35 / 11)
        self.assertEqual((ranks[0].dense_rank, ranks[0].sparse_rank), (2, 1))

    def test_endpoints_and_empty_branches(self):
        self.assertEqual([x.document_id for x in rank_documents(["a"], ["b"], dense_weight=1)], ["a"])
        self.assertEqual([x.document_id for x in rank_documents(["a"], ["b"], dense_weight=0)], ["b"])
        self.assertEqual([x.document_id for x in rank_documents([], ["b"], dense_weight=1)], ["b"])
        self.assertEqual([x.document_id for x in rank_documents(["a"], [], dense_weight=0)], ["a"])
        self.assertEqual(rank_documents([], []), [])

    def test_invalid_parameters(self):
        for w in (-1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                rank_documents([], [], dense_weight=w)
        for k in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                rank_documents([], [], rrf_k=k)

    def test_chunk_provenance(self):
        a1, a2, b1, c1 = point("a1", "a"), point("a2", "a"), point("b1", "b"), point("c1", "c")
        d = [a1, a2, b1]
        s = [b1, c1, a2]
        order = rank_point_documents(d, s)
        selected = select_chunks(order, d, s, max_documents=3, chunks_per_document=1)
        self.assertEqual([x.payload["document_id"] for x in selected],
                         [r.document_id for r in order])
        self.assertEqual(len(selected), 3)
        self.assertTrue(all(any(x is p for p in d + s) for x in selected))
        selected = select_chunks(order, d, s, max_documents=2, chunks_per_document=2)
        self.assertEqual(len({p.id for p in selected}), len(selected))
        self.assertLessEqual(len({p.payload["document_id"] for p in selected}), 2)

    def test_chunk_collision(self):
        a, b = point("one", "a"), point("one", "b")
        with self.assertRaises(ValueError):
            select_chunks(rank_point_documents([a], [b]), [a], [b], max_documents=2)

    def test_unicode_metrics_and_multigold(self):
        row = {"id": "q", "gold": ["Случайный лес.md", "Другой.md"],
               "ranked": ["Случайный лес.md", "Случайный лес.md", "Другой.md"], "ms": 5}
        result = calibrate.metrics([row])
        self.assertEqual(result["hit@1"], 1)
        self.assertEqual(result["recall@10"], 1)
        self.assertEqual(result["mrr@10"], 1)
        self.assertEqual(len(calibrate.normalize_row(row)["ranked"]), 2)

    def test_offline_replay_matches_query_ids(self):
        d = {"id": "q", "gold": ["a"], "ranked": ["b", "a"], "ms": 2}
        s = {"id": "q", "gold": ["a"], "ranked": ["a"], "ms": 3}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "old.json"
            entry = {"size": 256, "split": "validation", "metrics": {},
                     "details": {"dense": [d], "sparse": [s]}}
            p.write_text(json.dumps([entry]))
            result = calibrate.offline_replay(p, [.65], [10])["runs"][0]
            self.assertEqual(result["corrected"]["dense"]["mrr@10"], .5)
            fused = result["offline_fusion"]["weighted_doc_rrf_w0.65_k10"]
            self.assertEqual(fused["mrr@10"], 1)
            self.assertNotIn("latency_p50_ms", fused)
            entry["split"] = "test"
            p.write_text(json.dumps([entry]))
            with self.assertRaises(ValueError):
                calibrate.offline_replay(p, [.65], [10])

    def test_live_runner_with_fake_project_interfaces(self):
        class Resource:
            def __init__(self, *args, **kwargs):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass

        class Embed:
            dimension = 4
            model = SimpleNamespace(tokenizer=object())
            def embed_query(self, query):
                return query

        class BM(Resource):
            def encode_query(self, query):
                return query

        a, b = point("ca", "a"), point("cb", "b")

        class Store(Resource):
            def count(self):
                return 2
            def search_dense(self, vector, top_k):
                return [a, b][:top_k]
            def search_sparse(self, vector, top_k):
                return [b, a][:top_k]
            def search_hybrid(self, d, s, top_k, candidate_k):
                return [a, b][:top_k]

        class Engine(Resource):
            def index_file(self, path):
                return SimpleNamespace(document_id={"Лес.md": "a", "Другой.md": "b"}[
                    calibrate.canonical(path.name)])

        class Reranker(Resource):
            def rerank(self, query, candidates, top_k):
                return [SimpleNamespace(point=p) for p in reversed(candidates)][:top_k]

        exports = {
            "gpthub.embeddings.model": {"EmbeddingModel": Embed},
            "gpthub.rag.retrieval.tokenizer": {"LexicalTokenizer": Resource},
            "gpthub.rag.storage.vocabulary": {"Vocabulary": Resource},
            "gpthub.rag.retrieval.bm25": {"BM25Encoder": BM, "BM25Config": Resource},
            "gpthub.rag.storage.qdrant": {"VectorStore": Store},
            "gpthub.rag.retrieval.reranker": {"QwenReranker": Reranker, "RerankerConfig": Resource},
            "gpthub.rag.context_builder": {"ContextBuilder": Resource, "ContextConfig": Resource},
            "gpthub.rag.engine": {"RAGEngine": Engine, "RAGConfig": Resource},
        }
        modules = {}
        for name, symbols in exports.items():
            mod = ModuleType(name)
            mod.__dict__.update(symbols)
            modules[mod.__name__] = mod
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "corpus").mkdir()
            (root / "corpus" / "Лес.md").write_text("forest")
            (root / "corpus" / "Другой.md").write_text("other")
            (root / "queries.json").write_text(json.dumps(
                [{"id": "q", "query": "лес", "split": "validation", "relevant": ["Лес.md"]}]))
            args = calibrate.parser().parse_args([
                "--sizes", "256", "--depths", "30", "--weights", ".65",
                "--rrf-ks", "10", "--rerank", "--output", str(root / "output.json")])
            with patch.dict(sys.modules, modules), patch.object(calibrate, "ROOT", root):
                report = calibrate.live(args)
            modes = report["runs"][0]["by_depth"]["30"]["metrics"]
            self.assertEqual(modes["dense"]["hit@1"], 1)
            self.assertEqual(modes["rerank_candidates"]["hit@1"], 1)
            self.assertEqual(modes["reranked_same_candidates"]["hit@1"], 0)
            self.assertEqual(modes["rerank_candidates"]["recall@10"],
                             modes["reranked_same_candidates"]["recall@10"])
            self.assertTrue((root / "output.json").is_file())


if __name__ == "__main__":
    unittest.main()
