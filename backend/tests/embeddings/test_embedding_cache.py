from contextlib import closing
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from gpthub.embeddings.cache import CachedEmbeddingModel
from gpthub.rag.ingestion.representation import ContextualEmbeddingModel, RepresentationConfig
from gpthub.rag.models import Chunk


class CharTokenizer:
    def encode(self, text, add_special_tokens=False, truncation=False):
        return list(text) + ([0] if add_special_tokens else [])


class Base:
    dimension = 3
    model_name = "test-model"
    device = "cpu"
    batch_size = 16
    def __init__(self):
        self.model = SimpleNamespace(tokenizer=CharTokenizer(), max_seq_length=1000)
        self.calls = []
        self.queries = []
    def embed_texts(self, texts):
        self.calls.append(list(texts))
        return np.array([[1., len(t), sum(map(ord,t))%101] for t in texts],dtype=np.float32)
    def embed_query(self, q):
        self.queries.append(q)
        return np.array([1.,0.,0.],dtype=np.float32)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"cache.sqlite"
        self.base = Base()

    def cache(self, revision="test-r1", base=None):
        return CachedEmbeddingModel(base or self.base,self.path,revision=revision)

    def test_restart_and_duplicate_order(self):
        with self.cache() as c:
            x = c.embed_texts(["alpha","beta","alpha"])
            self.assertEqual(self.base.calls,[["alpha","beta"]])
            self.assertEqual(c.cache_stats(),dict(requests=3,disk_hits=0,encoded=2,duplicate_inputs=1))
        second = Base()
        with self.cache(base=second) as c:
            y = c.embed_texts(["beta","alpha","gamma"])
            np.testing.assert_array_equal(y[:2],x[[1,0]])
            self.assertEqual(second.calls,[["gamma"]])
            self.assertEqual(c.cache_stats()["disk_hits"],2)

    def test_revision_and_configuration_invalidation(self):
        with self.cache() as c:
            c.embed_texts(["x"])
        with self.cache(revision="test-r2") as c:
            self.assertEqual(c.cache_stats()["disk_hits"],0)
            c.embed_texts(["x"])
            self.assertEqual(c.cache_stats()["encoded"],1)
        self.base.model.max_seq_length = 500
        with self.cache() as c:
            c.embed_texts(["x"])
            self.assertEqual(c.cache_stats()["encoded"],1)

    def test_exact_semantic_input_and_no_mutation(self):
        a = Chunk("old","doc","body",0,{"source":"title.md","section":"one"})
        b = Chunk("new","doc","body",0,{"source":"title.md","section":"two"})
        with self.cache() as c:
            emb = ContextualEmbeddingModel(c, RepresentationConfig("section"))
            x = emb.embed_chunks([a,b])
            self.assertEqual(self.base.calls,[["title > one\n\nbody","title > two\n\nbody"]])
            self.assertEqual(a.text,"body")
            a.id = "different-id"
            np.testing.assert_array_equal(emb.embed_chunks([a]),x[:1])
            self.assertEqual(c.cache_stats()["disk_hits"],1)
            raw = ContextualEmbeddingModel(c, RepresentationConfig("raw"))
            raw.embed_chunks([a])
            self.assertEqual(self.base.calls[-1],["body"])
            emb.embed_query("query")
            emb.embed_query("query")
            self.assertEqual(self.base.queries,["query","query"])

    def test_corrupted_value_recomputed(self):
        with self.cache() as c:
            c.embed_texts(["x"])
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("UPDATE embeddings SET vector=?", (b"bad",))
        with self.cache() as c:
            c.embed_texts(["x"])
            self.assertEqual(c.cache_stats()["encoded"],1)
            self.assertEqual(c.cache_stats()["disk_hits"],0)

    def test_empty_batch_and_corrupt_encoder(self):
        with self.cache() as c:
            self.assertEqual(c.embed_texts([]).shape,(0,3))
            self.base.embed_texts = lambda texts: np.full((len(texts),3),np.nan)
            with self.assertRaises(ValueError):
                c.embed_texts(["x"])
        with closing(sqlite3.connect(self.path)) as conn, conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0],0)

    def test_unknown_revision_is_safe(self):
        with self.assertWarns(RuntimeWarning):
            with self.cache(revision=None) as c:
                c.embed_texts(["x"])
                namespace = c.namespace
        with self.assertWarns(RuntimeWarning):
            with self.cache(revision=None) as c:
                self.assertNotEqual(c.namespace,namespace)
                c.embed_texts(["x"])
                self.assertEqual(c.cache_stats()["encoded"],1)


if __name__ == "__main__":
    unittest.main()
