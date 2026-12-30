"""Run from backend/: python -m tests.rag.test_chunking
Optional: python -m tests.rag.test_chunking --qwen
"""
import random
import sys
import unittest
from uuid import uuid4

import numpy as np

from gpthub.rag.models import Document
from gpthub.rag.ingestion.chunking import (
    Budget, chunk_document, hierarchical_chunking, recursive_split,
    SEPARATORS, semantic_chunking,
)


def document(text, kind="txt"):
    return Document(
        id=str(uuid4()), filename=f"sample.{kind}", file_type=kind,
        content=text, content_hash="test", encoding="utf-8",
    )


def assert_chunks(test, doc, chunks, size, overlap, tokenizer=None):
    if not doc.content:
        test.assertEqual(chunks, [])
        return
    budget = Budget(size, overlap, tokenizer)
    test.assertTrue(chunks)
    previous_end = previous_start = 0
    for i, c in enumerate(chunks):
        a, b = c.metadata["start"], c.metadata["end"]
        test.assertEqual(c.index, i)
        test.assertEqual(c.document_id, doc.id)
        test.assertEqual(c.text, doc.content[a:b])
        test.assertTrue(0 <= a < b <= len(doc.content))
        test.assertLessEqual(budget.count(c.text), size)
        test.assertGreater(b, previous_end)
        test.assertGreaterEqual(a, previous_start)
        test.assertLessEqual(a, previous_end, "Gap in text coverage")
        if i:
            test.assertLessEqual(
                budget.count(doc.content[a:previous_end], overlap=True), overlap
            )
        previous_end, previous_start = b, a
    test.assertEqual(previous_end, len(doc.content))


class ToyTokenizer:
    """Deterministic tokenizer fixture: each 3 characters + one special token.

    Tests the budgeting API without downloading a neural model. Not Qwen.
    """
    def encode(self, text, *, add_special_tokens=True, truncation=False):
        assert not truncation
        return [0] * ((len(text) + 2) // 3 + int(add_special_tokens))


class ToyEmbedder:
    def embed_texts(self, texts):
        return np.asarray([
            [1.0, 0.0] if "Python" in t else [0.0, 1.0]
            for t in texts
        ], dtype=np.float32)


class ChunkingTests(unittest.TestCase):
    def test_baselines(self):
        doc = document("Hello! This is our first RAG document.\n")
        for strategy in ("fixed_size", "recursive", "structural", "auto"):
            assert_chunks(self, doc, chunk_document(doc, 20, 5, strategy), 20, 5)
        self.assertEqual(len(chunk_document(doc, 100, 5)), 1)

    def test_legacy_lossless(self):
        text = "alpha. Beta.\n\nРусский язык. " + "x" * 75
        for size in (1, 5, 15, 100):
            pieces = recursive_split(text, size, SEPARATORS)
            self.assertEqual("".join(pieces), text)
            self.assertTrue(all(0 < len(s) <= size for s in pieces))

    def test_smart_overlap(self):
        doc = document("One. Two. Three. Four. Five. Six. Seven.")
        chunks = chunk_document(doc, 17, 7, "recursive")
        assert_chunks(self, doc, chunks, 17, 7)
        self.assertTrue(any(c.metadata["start"] < p.metadata["end"]
                            for p, c in zip(chunks, chunks[1:])))
        # Every start is a sentence boundary, not the middle of a word.
        self.assertTrue(all(c.metadata["start"] == 0
                            or doc.content[c.metadata["start"]-1].isspace()
                            for c in chunks))

    def test_python(self):
        doc = document(
            "import math\n\n@staticmethod\ndef square(x):\n    return x ** 2\n\n"
            "class Calculator:\n    def add(self, a, b):\n        return a+b\n\n"
            "    def multiply(self, a, b):\n        return a*b\n", "py"
        )
        chunks = chunk_document(doc, 65, 12)
        assert_chunks(self, doc, chunks, 65, 12)
        symbols = {c.metadata.get("symbol") for c in chunks}
        self.assertIn("square", symbols)
        self.assertIn("Calculator.add", symbols)
        self.assertIn("Calculator.multiply", symbols)
        square = next(c for c in chunks if c.metadata.get("symbol") == "square")
        self.assertTrue(square.text.startswith("@staticmethod"))
        for c in chunks:
            self.assertEqual(c.metadata["start_line"],
                             doc.content[:c.metadata["start"]].count("\n") + 1)

    def test_invalid_python_and_json(self):
        for kind, text in (("py", "def broken(\n    return"), ("json", "{oops")):
            doc = document(text, kind)
            chunks = chunk_document(doc, 10, 2)
            assert_chunks(self, doc, chunks, 10, 2)
            self.assertEqual(chunks[0].metadata["fallback"], "invalid_syntax")

    def test_markdown(self):
        doc = document("# Main\nIntro.\n```py\n# not a heading\nprint(1)\n```\n"
                       "## Child\nDetails.\n", "md")
        chunks = chunk_document(doc, 100, 10)
        assert_chunks(self, doc, chunks, 100, 10)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1].metadata["heading_path"], ["Main", "Child"])
        self.assertIn("# not a heading", chunks[0].text)
        # When the surrounding section is too big, the short fenced block
        # must nevertheless survive in one piece.
        chunks = chunk_document(doc, 40, 8)
        self.assertTrue(any("```py\n# not a heading\nprint(1)\n```\n" in c.text
                            for c in chunks))

    def test_tables(self):
        doc = document("Sheet: A\nname | score\nSVM | 0.9\nKNN | 0.8\n\n"
                       "Sheet: B\nmetric | value\nF1 | 0.85\n", "xlsx")
        chunks = chunk_document(doc, 30, 8)
        assert_chunks(self, doc, chunks, 30, 8)
        for c in chunks:
            sheet = c.metadata["sheet"]
            self.assertIn(sheet, ("A", "B"))
            self.assertEqual(c.metadata["sheet_first_row"],
                             "name | score" if sheet == "A" else "metric | value")
            self.assertFalse("Sheet: A" in c.text and "Sheet: B" in c.text)
        csv_doc = document("name: SVM | score: 0.9\nname: KNN | score: 0.8\n", "csv")
        chunks = chunk_document(csv_doc, 26, 5)
        assert_chunks(self, csv_doc, chunks, 26, 5)
        self.assertTrue(all(c.text.startswith("name:") for c in chunks))

    def test_json_and_tex(self):
        for text, kind in [
            ('{"items":[1,2,3], "value":"abc", "nested":{"x":2}}', "json"),
            ('[1, 2, {"nested":[1,2,3]}, 4]', "json"),
            (r"\section{Intro}" + "\nText.\n" + r"\subsection{Math}" + "\n$$x^2$$\n" + "End.", "tex"),
        ]:
            doc = document(text, kind)
            assert_chunks(self, doc, chunk_document(doc, 22, 4), 22, 4)

    def test_token_budgets(self):
        tok = ToyTokenizer()
        doc = document("Русский. English! " * 15 + "x" * 120)
        for strategy in ("fixed_size", "recursive", "auto"):
            chunks = chunk_document(doc, 12, 3, strategy, tokenizer=tok)
            assert_chunks(self, doc, chunks, 12, 3, tok)
            self.assertTrue(all(c.metadata["size_unit"] == "tokens" for c in chunks))

    def test_hierarchy(self):
        doc = document(("One. Two. Three. Four. Five. Six. Seven.\n") * 7)
        result = hierarchical_chunking(doc, 80, 25, 5)
        assert_chunks(self, doc, result.parents, 80, 0)
        assert_chunks(self, doc, result.children, 25, 5)
        parents = {p.id: p for p in result.parents}
        for child in result.children:
            p = parents[child.metadata["parent_id"]]
            self.assertLessEqual(p.metadata["start"], child.metadata["start"])
            self.assertGreaterEqual(p.metadata["end"], child.metadata["end"])
            self.assertEqual(child.metadata["level"], "child")

    def test_semantic(self):
        doc = document("Python language. Python programs. Python code. "
                       "Economics studies markets. Economics studies prices.")
        chunks = semantic_chunking(doc, 70, 8, embedder=ToyEmbedder(), threshold=0.5)
        assert_chunks(self, doc, chunks, 70, 8)
        self.assertTrue(any(c.text.startswith("Economics") for c in chunks))
        self.assertFalse(any("Python" in c.text and "Economics" in c.text for c in chunks))

    def test_empty_and_invalid_parameters(self):
        for strategy in ("fixed_size", "recursive", "structural", "auto", "semantic"):
            kwargs = {"embedder": ToyEmbedder()} if strategy == "semantic" else {}
            self.assertEqual(chunk_document(document(""), 20, 4, strategy, **kwargs), [])
            with self.assertRaises(ValueError):
                chunk_document(document("x"), 10, 10, strategy, **kwargs)
        with self.assertRaises(ValueError):
            chunk_document(document("x"), strategy="unknown")

    def test_randomized(self):
        rng = random.Random(17)
        for _ in range(150):
            text = "".join(rng.choice("abc abc.\nЯα😀\t") for _ in range(rng.randrange(200)))
            doc = document(text)
            size = rng.randint(2, 40)
            overlap = rng.randrange(size)
            for strategy in ("fixed_size", "recursive"):
                assert_chunks(self, doc, chunk_document(doc, size, overlap, strategy), size, overlap)
            size = rng.randint(3, 25)
            overlap = rng.randrange(size)
            for strategy in ("fixed_size", "recursive"):
                tok = ToyTokenizer()
                assert_chunks(self, doc, chunk_document(doc, size, overlap, strategy, tokenizer=tok),
                              size, overlap, tok)


def test_real_qwen():
    from gpthub.embeddings.model import EmbeddingModel

    model = EmbeddingModel()
    tok = model.model.tokenizer
    doc = document(("Нейронные сети используются для обучения. Python supports OOP.\n") * 100)
    for strategy in ("fixed_size", "recursive", "semantic"):
        chunks = chunk_document(doc, 128, 24, strategy, tokenizer=tok, embedder=model)
        assert_chunks(unittest.TestCase(), doc, chunks, 128, 24, tok)
        print(f"Qwen {strategy}: {len(chunks)} chunks, max input tokens = "
              f"{max(len(tok.encode(c.text, add_special_tokens=True, truncation=False)) for c in chunks)}")


if __name__ == "__main__":
    real = "--qwen" in sys.argv
    if real:
        sys.argv.remove("--qwen")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ChunkingTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    if real:
        test_real_qwen()
