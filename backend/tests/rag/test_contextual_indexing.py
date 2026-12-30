import copy
from types import SimpleNamespace
import unittest

from gpthub.rag.models import Chunk, Document
from gpthub.rag.ingestion.chunking import hierarchical_chunking
from gpthub.rag.ingestion.representation import (
    RepresentationConfig, ContextualEmbeddingModel, build_retrieval_text,
)
from benchmarks.semantic_eval import (
    ParallelIndex, evidence_coverage, paired, diagnostic_row, summarize, load_inputs,
)
from benchmarks.calibrate import ROOT


class CharTokenizer:
    """Stand-in only for deterministic boundary checks; not a neural model."""
    def encode(self, text, add_special_tokens=False, truncation=False):
        return list(text) + ([0] if add_special_tokens else [])


class Base:
    dimension = 2
    model_name = "test-double"
    model = SimpleNamespace(tokenizer=CharTokenizer(), max_seq_length=1000)

    def embed_texts(self, texts):
        self.last = list(texts)
        return self.last

    def embed_chunks(self, chunks):
        return self.embed_texts([c.text for c in chunks])

    def embed_query(self, query):
        return ("unchanged", query)


class RepresentationTests(unittest.TestCase):
    def setUp(self):
        self.tok = CharTokenizer()
        self.c = Chunk("id", "doc", "Объяснение.\n", 0, {
            "source": "Layer Normalization.md",
            "heading_path": ["Layer Normalization", "Обучение", "Статистики"],
            "start": 10, "end": 22,
            "path": "/Users/me/private/Layer Normalization.md",
        })

    def test_exact_raw(self):
        self.assertEqual(build_retrieval_text(self.c, self.tok, RepresentationConfig("raw")),
                         self.c.text)

    def test_title_and_section_do_not_mutate(self):
        old = copy.deepcopy(self.c)
        self.assertEqual(build_retrieval_text(self.c, self.tok, RepresentationConfig("title")),
                         "Layer Normalization\n\n" + self.c.text)
        val = build_retrieval_text(self.c, self.tok)
        self.assertEqual(val, "Layer Normalization > Обучение > Статистики\n\n" + self.c.text)
        self.assertEqual(old, self.c)
        self.assertNotIn("/Users/", val)

    def test_budgets_keep_body(self):
        self.assertEqual(build_retrieval_text(self.c, self.tok,
                                             RepresentationConfig(max_prefix_tokens=3)),
                         self.c.text)
        self.assertEqual(build_retrieval_text(self.c, self.tok, max_sequence_length=10),
                         self.c.text)
        self.assertEqual(build_retrieval_text(self.c, self.tok,
                                             RepresentationConfig(max_prefix_tokens=0)),
                         self.c.text)
        val = build_retrieval_text(self.c, self.tok, RepresentationConfig(max_prefix_tokens=22))
        self.assertTrue(val.endswith(self.c.text))
        self.assertLessEqual(len(val)-len(self.c.text), 22)

    def test_non_markdown_labels(self):
        for meta, prefix in [
            ({"source": "module.py", "symbol": "Model.run"}, "module.py > Model.run"),
            ({"source": "data.xlsx", "sheet": "Sales"}, "data > Sales"),
            ({"path": "/private/file.txt"}, "file"),
            ({"source": "a.md", "section": "Intro"}, "a > Intro"),
        ]:
            c = Chunk("id", "doc", "content", 0, meta)
            self.assertEqual(build_retrieval_text(c,self.tok), prefix+"\n\ncontent")

    def test_empty_metadata_and_unicode(self):
        c = Chunk("id", "doc", "same", 0, {})
        self.assertEqual(build_retrieval_text(c,self.tok), "same")
        c.metadata = {"source": "и\u0306.md", "heading_path": ["й"]}
        self.assertEqual(build_retrieval_text(c,self.tok), "й\n\nsame")

    def test_shared_adapter(self):
        b = Base()
        model = ContextualEmbeddingModel(b)
        self.assertIs(model.model, b.model)
        self.assertEqual(model.dimension, b.dimension)
        self.assertEqual(model.embed_query("query"), b.embed_query("query"))
        self.assertEqual(model.embed_chunks([self.c]), [build_retrieval_text(self.c, self.tok)])
        self.assertEqual(model.embed_chunks([]), [])
        raw = ContextualEmbeddingModel(b, RepresentationConfig("raw"))
        self.assertEqual(raw.embed_chunks([self.c]), [self.c.text])

    def test_real_chunker_preserves_offsets(self):
        text = "# Нормализация\n\n## Статистики\n\n" + "Средние и дисперсии. " * 20
        d = Document("doc", "Нормализация.md", "md", text, "hash")
        children = hierarchical_chunking(d, parent_size=200, child_size=80,
                                        overlap=10, tokenizer=self.tok).children
        self.assertGreater(len(children), 2)
        for c in children:
            a,b = c.metadata["start"], c.metadata["end"]
            self.assertEqual(c.text, text[a:b])
            self.assertTrue(build_retrieval_text(c,self.tok).endswith(text[a:b]))
        self.assertTrue(any("Статистики" in build_retrieval_text(c,self.tok).split("\n\n")[0]
                            for c in children if c.metadata.get("section")=="Статистики"))

    def test_invalid_mode(self):
        for kwargs in ({"mode":"bad"}, {"max_prefix_tokens":-1}, {"heading_depth":0}):
            with self.assertRaises(ValueError):
                RepresentationConfig(**kwargs)


class BenchmarkTests(unittest.TestCase):
    def point(self, doc, a, b):
        return SimpleNamespace(id=f"{doc}-{a}", score=.5,
                               payload={"document_id":doc, "text":"x"*(b-a),
                                        "metadata":{"start":a,"end":b}})

    def test_evidence_union(self):
        e = [{"path":"a.md","start":10,"end":20}]
        p = [self.point("a",8,15),self.point("a",12,18),self.point("b",10,20)]
        self.assertAlmostEqual(evidence_coverage(e,p,{"a":"a.md","b":"b.md"}),.8)
        self.assertIsNone(evidence_coverage([],p,{}))

    def test_contrast_and_paired(self):
        q = {"id":"q", "query":"question","relevant":["a.md"],"contrast":["b.md"]}
        ids = {"a":"a.md","b":"b.md"}
        p = [self.point("b",0,10), self.point("a",0,10)]
        a = diagnostic_row(q,["b.md","a.md"],p,ids,1)
        b = diagnostic_row(q,["a.md","b.md"],p[::-1],ids,1)
        self.assertEqual(a["contrast_outcome@10"],"confusable")
        self.assertEqual(summarize([b])["contrast_preference@10"],1)
        self.assertEqual(paired([a],[b])["improved"],["q"])
        c = diagnostic_row(q,[],[],ids,1)
        self.assertEqual(c["contrast_outcome@10"],"both_missing")

    def test_shared_index(self):
        class Store:
            def add_chunks(self, **kw): self.kw = kw
            def count(self): return len(self.kw["chunks"])
            def delete_document(self, doc): self.deleted = doc
        models = {k: ContextualEmbeddingModel(Base(), RepresentationConfig(k))
                  for k in ("raw","section")}
        stores = {k: Store() for k in models}
        index = ParallelIndex(models,stores)
        chunks = [Chunk("c","d","body",0,{"source":"title.md"})]
        sparse = ["existing sparse vector"]
        index.add_chunks(chunks,["body"],sparse)
        self.assertEqual(index.count(),1)
        self.assertEqual(stores["section"].kw["dense_vectors"],["title\n\nbody"])
        self.assertIs(stores["raw"].kw["chunks"],stores["section"].kw["chunks"])
        self.assertIs(stores["raw"].kw["sparse_vectors"],sparse)
        self.assertIs(stores["section"].kw["sparse_vectors"],sparse)
        index.delete_document("d")
        self.assertTrue(all(s.deleted=="d" for s in stores.values()))

    def test_data_integrity(self):
        # The ZIP does not duplicate the corpus; it must already be installed.
        if not (ROOT/"corpus").is_dir():
            self.skipTest("Existing Obsidian corpus not installed")
        files, groups = load_inputs(ROOT,["v4","contrast"])
        self.assertEqual(len(files),664)
        self.assertEqual(len(groups["v4"]),150)
        self.assertEqual(len(groups["contrast"]),17)


if __name__ == "__main__":
    unittest.main()
