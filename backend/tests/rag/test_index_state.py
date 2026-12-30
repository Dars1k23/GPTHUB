import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gpthub.rag.retrieval.bm25 import BM25Encoder
from gpthub.rag.context_builder import ContextBuilder
from gpthub.rag.storage.catalog import IndexState
from gpthub.rag.engine import RAGEngine
from gpthub.rag.retrieval.tokenizer import LexicalTokenizer
from gpthub.rag.storage.qdrant import VectorStore
from gpthub.rag.storage.vocabulary import Vocabulary


class Embedding:
    dimension = 2
    model = SimpleNamespace(tokenizer=None)

    def embed_chunks(self, chunks):
        return np.tile([1.0, 0.0], (len(chunks), 1))


@contextmanager
def engine(root):
    vocabulary_path = root / "vocabulary.sqlite3"
    with (
        IndexState(root / "catalog.sqlite3", vocabulary_path) as state,
        Vocabulary(vocabulary_path) as vocabulary,
        VectorStore(2, path=str(root / "vectors")) as store,
    ):
        bm25 = BM25Encoder(LexicalTokenizer(), vocabulary)
        yield RAGEngine(Embedding(), bm25, store, None, ContextBuilder(token_counter=len), state=state)


class RestartTests(unittest.TestCase):
    def test_restart_update_and_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "note.txt"
            path.write_text("Код проекта ALPHA_538")
            with engine(root) as rag:
                original = rag.index_file(path)
                parents = set(rag.parents)
            with engine(root) as rag:
                self.assertEqual(set(rag.parents), parents)
                self.assertTrue(rag.index_file(path).skipped)
                self.assertIn("ALPHA_538", rag.search("ALPHA_538", mode="bm25").context)
                path.write_text("Код проекта ALPHA_539")
                updated = rag.index_file(path)
                self.assertNotEqual(updated.document_id, original.document_id)
                self.assertEqual(rag.vector_store.count(), updated.chunk_count)
            with engine(root) as rag:
                self.assertEqual(list(rag.documents), [updated.document_id])
                self.assertTrue(rag.delete_document(updated.document_id))
            with engine(root) as rag:
                self.assertFalse(rag.documents)
                self.assertEqual(rag.vector_store.count(), 0)
