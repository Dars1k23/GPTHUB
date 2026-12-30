"""Run from backend/: python -m tests.rag.test_context_builder

Optional: --integration checks real Qdrant/RerankedResult objects.
Optional: --tokenizer MODEL_ID checks a real Hugging Face tokenizer.
"""
from __future__ import annotations

import argparse
import random
import unittest
from types import SimpleNamespace
from uuid import uuid4

from gpthub.rag.context_builder import (
    ContextBuilder, ContextConfig, shingle_jaccard,
)


class ToyTokenizer:
    """One Unicode character per token; deterministic and offline."""
    def encode(self, text, *, add_special_tokens, truncation):
        assert not add_special_tokens
        assert not truncation
        return list(text)


def builder(**kwargs):
    return ContextBuilder(ToyTokenizer(), ContextConfig(**kwargs))


def candidate(text, rank=1, *, doc="doc", id=None, start=None,
              end=None, file="example.txt", parent_id=None):
    metadata = {
        "source": file, "file_type": file.rsplit(".", 1)[-1],
        "start": start, "end": end if end is not None else (
            None if start is None else start + len(text)
        ),
        "parent_id": parent_id,
    }
    point = SimpleNamespace(
        id=id or str(uuid4()),
        payload={"document_id": doc, "text": text, "metadata": metadata},
    )
    return SimpleNamespace(
        point=point, rank=rank, original_rank=rank + 1,
        retrieval_score=1 / rank, reranker_score=1 / rank,
    )


def parent(text, *, start=0, doc="doc", id="p", file="example.txt"):
    return SimpleNamespace(
        id=id, document_id=doc, text=text,
        metadata={"source": file, "file_type": file.rsplit(".", 1)[-1],
                  "start": start, "end": start + len(text), "level": "parent"},
    )


class ContextBuilderTests(unittest.TestCase):
    def assert_accounting(self, result):
        self.assertLessEqual(result.token_count, result.token_budget)
        self.assertEqual(len(result.fragments), len(result.references))
        self.assertEqual(
            result.input_count,
            result.included_candidates + result.invalid_count
            + result.near_duplicate_skipped + result.budget_skipped,
        )

    def assert_reference_text(self, result, original_chunks):
        for i, fragment in enumerate(result.fragments, 1):
            self.assertEqual(fragment.sources, result.references[f"S{i}"])
            for source in fragment.sources:
                self.assertEqual(
                    fragment.text[source.fragment_start:source.fragment_end],
                    original_chunks[source.chunk_id],
                )

    def test_empty_and_invalid(self):
        bad = candidate("   ")
        missing = candidate("Missing doc")
        missing.point.payload.pop("document_id")
        invalid_score = candidate("bad score")
        invalid_score.reranker_score = float("nan")
        result = builder().build([bad, missing, invalid_score])
        self.assertEqual(result.text, "")
        self.assertEqual(result.token_count, 0)
        self.assertEqual(result.invalid_count, 3)
        self.assert_accounting(result)
        self.assertEqual(builder(max_context_tokens=0).build([]).text, "")
        with self.assertRaises(ValueError):
            ContextBuilder()
        with self.assertRaises(ValueError):
            ContextConfig(near_duplicate_threshold=1.1)

    def test_overlap_and_citations(self):
        a = candidate("abcdefgh", 2, start=0, id="a")
        b = candidate("efghijkl", 1, start=4, id="b")
        result = builder().build([a, b])
        self.assertEqual(len(result.fragments), 1)
        f = result.fragments[0]
        self.assertEqual(f.text, "abcdefghijkl")
        self.assertEqual((f.start, f.end, f.rank), (0, 12, 1))
        self.assertEqual(f.reranker_score, b.reranker_score)
        self.assertEqual(result.overlap_merges, 1)
        self.assertTrue(result.text.startswith("[S1]"))
        self.assert_reference_text(result, {"a": "abcdefgh", "b": "efghijkl"})
        self.assert_accounting(result)

    def test_containment_and_bridge(self):
        original = "0123456789ABCDEFGHIJ"
        spans = [(0, 6), (12, 20), (4, 14), (3, 5)]
        candidates = [
            candidate(original[a:b], i, start=a, id=str(i))
            for i, (a, b) in enumerate(spans, 1)
        ]
        result = builder().build(candidates)
        self.assertEqual(len(result.fragments), 1)
        self.assertEqual(result.fragments[0].text, original)
        self.assertEqual(result.overlap_merges, 3)
        self.assert_reference_text(
            result, {str(i): original[a:b] for i, (a, b) in enumerate(spans, 1)}
        )

    def test_no_false_merges(self):
        cases = [
            [candidate("abcdef", start=0), candidate("ZZgh", 2, start=4)],
            [candidate("abcdef", start=0), candidate("efgh", 2, start=4, doc="other")],
            [candidate("abcdef", start=0), candidate("efgh", 2, start=4, end=99)],
            [candidate("abcdef", start=0), candidate("ghij", 2, start=8)],
            [candidate("abcdef"), candidate("efgh", 2)],
        ]
        for candidates in cases:
            with self.subTest(candidates=candidates):
                self.assertEqual(len(builder().build(candidates).fragments), 2)

    def test_adjacent_policy(self):
        candidates = [candidate("abc", start=0), candidate("def", 2, start=3)]
        self.assertEqual(len(builder().build(candidates).fragments), 2)
        result = builder(merge_adjacent=True).build(candidates)
        self.assertEqual(result.fragments[0].text, "abcdef")
        self.assertEqual(len(result.fragments), 1)

    def test_exact_dedup_other_documents(self):
        candidates = [
            candidate("def square(x):\n    return x*x", 2, id="a", file="a.py"),
            candidate("def square(x):\n    return x*x", 1, id="b", file="b.py", doc="b"),
        ]
        result = builder().build(candidates)
        self.assertEqual(result.exact_duplicates_removed, 1)
        self.assertEqual(len(result.fragments), 1)
        self.assertEqual(result.fragments[0].filename, "b.py")
        self.assertEqual({r.chunk_id for r in result.references["S1"]}, {"a", "b"})
        self.assertEqual(result.included_candidates, 2)
        self.assert_accounting(result)

    def test_budget_includes_headers_and_separators(self):
        candidates = [
            candidate("A" * 1000, 1, doc="long"),
            candidate("short", 2, doc="short"),
            candidate("other", 3, doc="other"),
        ]
        single = builder().build([candidates[1]])
        budget = len(single.text)
        result = builder(max_context_tokens=budget).build(candidates)
        self.assertEqual(result.text, single.text)
        self.assertEqual(result.token_count, budget)
        self.assertEqual(result.budget_skipped, 2)
        self.assert_accounting(result)

    def test_custom_counter(self):
        def counter(text):
            return len(text.encode("utf-8"))
        b = ContextBuilder(config=ContextConfig(max_context_tokens=100),
                           token_counter=counter)
        result = b.build([candidate("Привет, мир!"), candidate("Python", 2)])
        self.assertEqual(result.token_count, counter(result.text))
        self.assert_accounting(result)

    def test_parent_expansion_and_cache(self):
        p = parent("prefix CHILD suffix SECOND end")
        calls = []
        def lookup(id):
            calls.append(id)
            return p
        candidates = [
            candidate("CHILD", 1, start=7, parent_id="p", id="c1"),
            candidate("SECOND", 2, start=20, parent_id="p", id="c2"),
        ]
        result = ContextBuilder(ToyTokenizer(), parent_lookup=lookup).build(candidates)
        self.assertEqual(result.fragments[0].text, p.text)
        self.assertEqual(len(result.fragments), 1)
        self.assertEqual(calls, ["p"])
        self.assertEqual(result.expanded_parents, 1)
        self.assertEqual(result.included_candidates, 2)
        self.assertEqual({m.chunk_id for m in result.fragments[0].matches}, {"c1", "c2"})
        self.assertEqual(result.references["S1"][0].chunk_id, "p")
        self.assert_reference_text(result, {"p": p.text, "c1": "CHILD", "c2": "SECOND"})
        self.assert_accounting(result)

    def test_parent_fallback_preserves_other_matches(self):
        child = candidate("CHILD", 1, start=0, parent_id="p", id="c")
        other = candidate("OTHER", 2, doc="other", id="other")
        kids = builder().build([child, other])
        config = ContextConfig(max_context_tokens=kids.token_count)
        b = ContextBuilder(ToyTokenizer(), config, parent_lookup=lambda _: parent("CHILD" + "!" * 30))
        result = b.build([child, other])
        self.assertEqual(result.text, kids.text)
        self.assertEqual(result.expanded_parents, 0)
        self.assertEqual(result.included_candidates, 2)
        self.assert_accounting(result)

    def test_missing_wrong_and_oversized_parent(self):
        child = candidate("CHILD", start=0, parent_id="p")
        parents = [None, parent("CHILD extra", doc="wrong"),
                   parent("WRONG extra"),
                   parent("CHILD extra", id="other"),
                   parent("CHILD" + "x" * 200)]
        for p in parents:
            with self.subTest(parent=p):
                config = ContextConfig(max_parent_tokens=100)
                result = ContextBuilder(ToyTokenizer(), config,
                                        parent_lookup=lambda _: p).build([child])
                self.assertEqual(result.fragments[0].text, "CHILD")
                self.assertEqual(result.expanded_parents, 0)

    def test_near_duplicate_policy(self):
        # Distinct text, nearly identical shingles. We retain only exact
        # provenance and never pretend the dropped text is an exact copy.
        a = " ".join(f"word{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(70))
        b = a + " extra"
        self.assertGreater(shingle_jaccard(a, b), 0.9)
        candidates = [candidate(a, 1, doc="a", id="a"),
                      candidate(b, 2, doc="b", id="b")]
        self.assertEqual(builder().build(candidates).included_candidates, 2)
        result = builder(near_duplicate_threshold=0.9).build(candidates)
        self.assertEqual(result.near_duplicate_skipped, 1)
        self.assertEqual(result.references["S1"][0].chunk_id, "a")
        self.assert_accounting(result)
        code = [candidate(a, 1, doc="a", file="a.py"),
                candidate(b, 2, doc="b", file="b.py")]
        self.assertEqual(builder(near_duplicate_threshold=0.9).build(code).included_candidates, 2)
        numbers = [candidate(a + " 100", 1, doc="a"),
                   candidate(a + " 101", 2, doc="b")]
        self.assertEqual(builder(near_duplicate_threshold=0.9).build(numbers).included_candidates, 2)

    def test_randomized_source_integrity(self):
        rng = random.Random(2026)
        for _ in range(60):
            original = "".join(rng.choices("abcdef\n0123 ", k=120))
            spans = [(rng.randrange(100), rng.randrange(1, 21)) for _ in range(15)]
            chunks = {str(i): original[a:a + n] for i, (a, n) in enumerate(spans, 1)}
            candidates = [
                candidate(chunks[str(i)], i, start=a, id=str(i))
                for i, (a, _) in enumerate(spans, 1)
            ]
            rng.shuffle(candidates)
            b = builder(max_context_tokens=rng.randrange(50, 500))
            result = b.build(candidates)
            self.assert_accounting(result)
            self.assertEqual(result.token_count, len(result.text))
            self.assert_reference_text(result, chunks)
            for fragment in result.fragments:
                self.assertEqual(fragment.text, original[fragment.start:fragment.end])


def real_integration():
    from qdrant_client import models
    from gpthub.rag.models import Chunk
    from gpthub.rag.retrieval.results import RerankedResult

    text = "def search():\n    return 'result'\n"
    doc_id = str(uuid4())
    p = Chunk(id=str(uuid4()), document_id=doc_id, text=text, index=0,
              metadata={"source": "search.py", "file_type": "py",
                        "start": 0, "end": len(text), "level": "parent"})
    child_id = str(uuid4())
    child_text = text[:13]
    point = models.ScoredPoint(
        id=child_id, version=0, score=0.8,
        payload={"document_id": doc_id, "text": child_text, "index": 0,
                 "metadata": {"source": "search.py", "file_type": "py",
                              "start": 0, "end": len(child_text), "parent_id": p.id}},
    )
    rank = RerankedResult(
        point=point, retrieval_score=0.8, reranker_score=0.95,
        original_rank=2, rank=1,
    )
    b = ContextBuilder(ToyTokenizer(), parent_lookup=lambda _: p)
    result = b.build([rank])
    assert result.fragments[0].text == text
    assert result.expanded_parents == 1
    print("Real RerankedResult + Chunk integration: OK")


def real_tokenizer(model_id):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    b = ContextBuilder(tok, ContextConfig(max_context_tokens=128))
    result = b.build([
        candidate("Нейронные сети используются для обучения.", 1),
        candidate("Python supports async functions.", 2, doc="code"),
        candidate("Очень длинный фрагмент. " * 200, 3, doc="long"),
    ])
    assert result.token_count == len(tok.encode(
        result.text, add_special_tokens=False, truncation=False,
    )) <= 128
    assert result.fragments
    print(f"Real tokenizer {model_id}: {result.token_count}/128 tokens, OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--integration", action="store_true")
    parser.add_argument("--tokenizer", default=None)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ContextBuilderTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.integration:
        real_integration()
    if args.tokenizer:
        real_tokenizer(args.tokenizer)
