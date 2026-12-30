"""Integration with real engine/chunker and instrumented dependency doubles."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import router_eval
from gpthub.rag.models import Chunk
from tests.embeddings.test_embedding_cache import Base


class RunnerTests(unittest.TestCase):
    def test_exact_corpus_annotations(self):
        if not (router_eval.ROOT/"corpus").exists():
            self.skipTest("Obsidian corpus not installed")
        files, groups = router_eval.inputs(["v4","contrast","exact"])
        self.assertEqual(len(files),664)
        self.assertEqual([len(groups[x]) for x in ("v4","contrast","exact")],[150,17,13])

    def test_replay_strips_latency_and_routes(self):
        def row(qid, q, ranking):
            return dict(id=qid, query=q, gold=["a"], ranked=ranking,
                        contrast=[], gold_rank=ranking.index("a")+1,
                        ms=42, **{"evidence_coverage@10":1.0})
        qs = [("1","Почему?",["a","b"]),("2","hello_world",["b","a"])]
        d = [row(*q) for q in qs]
        s = [row(q[0],q[1],q[2][::-1]) for q in qs]
        obj = {"groups":{"v4":{"details":{"section_dense":d,"sparse_shared":s,"section_hybrid":d}}}}
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"source.json"
            p.write_text(json.dumps(obj))
            r = router_eval.replay(p)["groups"]["v4"]
        self.assertEqual(r["route_counts"],{"dense":1,"bm25":1})
        self.assertEqual(r["metrics"]["router"]["hit@1"],1)
        self.assertNotIn("latency_p50_ms",r["metrics"]["router"])

    def test_full_runner_caches_across_runs(self):
        class CacheBase(Base):
            pass

        class Vocab:
            def __enter__(self): return self
            def __exit__(self,*exc): pass

        class Encoder:
            def __init__(self,*args): pass
            def encode_chunks(self,chunks): return [None for _ in chunks]
            def encode_query(self,query): return query

        class Store:
            def __init__(self,dimension):
                self.dimension=dimension
                self.points=[]
            def __enter__(self): return self
            def __exit__(self,*exc): pass
            def add_chunks(self,chunks,dense_vectors,sparse_vectors):
                assert len(chunks)==len(dense_vectors)==len(sparse_vectors)
                self.points.extend(SimpleNamespace(id=c.id,score=.5,payload={
                    "document_id":c.document_id,"text":c.text,"metadata":c.metadata,"index":c.index
                }) for c in chunks)
            def search_dense(self,vector,**kw): return self.points[:kw["top_k"]]
            def search_sparse(self,vector,**kw): return self.points[:kw["top_k"]]
            def count(self): return len(self.points)

        doubles = {
            "gpthub.embeddings.model":{"EmbeddingModel":CacheBase},
            "gpthub.rag.retrieval.tokenizer":{"LexicalTokenizer":object},
            "gpthub.rag.storage.vocabulary":{"Vocabulary":Vocab},
            "gpthub.rag.retrieval.bm25":{"BM25Encoder":Encoder,"BM25Config":lambda **kw:kw},
            "gpthub.rag.storage.qdrant":{"VectorStore":Store},
        }
        modules = {}
        for name,attrs in doubles.items():
            modules[name]=ModuleType(name)
            modules[name].__dict__.update(attrs)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"corpus").mkdir()
            (root/"corpus"/"note.md").write_text("exact_marker",encoding="utf-8")
            query=dict(id="q1",query="exact_marker",relevant=["note.md"],split="validation",
                       evidence=[dict(path="note.md",start=0,end=12,text="exact_marker")])
            (root/"router_exact_queries.json").write_text(json.dumps([query]))
            args=SimpleNamespace(groups=["exact"],no_cache=False,cache=root/"cache.sqlite",
                                 cache_revision="fake-immutable",output=root/"out.json")
            with patch.dict(sys.modules,modules),patch.object(router_eval,"ROOT",root):
                first=router_eval.live(args)
                second=router_eval.live(args)
            self.assertEqual(first["cache"]["encoded"],1)
            self.assertEqual(second["cache"]["encoded"],0)
            self.assertEqual(second["cache"]["disk_hits"],1)
            self.assertEqual(second["groups"]["exact"]["route_counts"],{"bm25":1})
            self.assertEqual(second["groups"]["exact"]["metrics"]["router"]["literal_hit@10"],1)
            self.assertTrue(args.output.exists())


if __name__=="__main__":
    unittest.main()
