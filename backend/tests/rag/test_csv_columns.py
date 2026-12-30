"""Проверки сохранности колонок CSV и TSV."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gpthub.rag.ingestion.loaders import load_document
from tests.rag.test_index_state import engine


class CsvColumnTests(unittest.TestCase):
    def load(self, text, suffix=".csv"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ("sample" + suffix)
            path.write_text(text, encoding="utf-8")
            return load_document(path)

    def test_duplicates_keep_values_and_positions(self):
        doc = self.load("id,name,id\nred,example,blue\n")
        self.assertEqual(doc.metadata["columns"], ["id", "name", "id"])
        self.assertEqual(doc.content, "id [столбец 1]: red | name: example | id [столбец 3]: blue")

    def test_regular_csv_and_quoted_values(self):
        doc = self.load('city,note\nМосква,"раз, два"\n\n')
        self.assertEqual(doc.content, "city: Москва | note: раз, два")
        self.assertEqual(doc.metadata["row_count"], 1)

    def test_tsv_and_short_row(self):
        doc = self.load("x\tx\na\tb\n", ".tsv")
        self.assertEqual(doc.content, "x [столбец 1]: a | x [столбец 2]: b")
        short = self.load("x,x\na\n")
        self.assertEqual(short.content, "x [столбец 1]: a | x [столбец 2]: ")

    def test_existing_csv_reindexed_if_extraction_changed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "items.csv"
            path.write_text("id,id\nred,blue\n", encoding="utf-8")
            # Имитируем запись прежнего загрузчика с потерянной первой ячейкой.
            old = load_document(path)
            old.content = "id: blue"
            with engine(root) as rag:
                with patch("gpthub.rag.engine.load_document", return_value=old):
                    original = rag.index_file(path)
            with engine(root) as rag:
                updated = rag.index_file(path)
                self.assertEqual(original.content_hash, updated.content_hash)
                self.assertNotEqual(original.document_id, updated.document_id)
                self.assertFalse(updated.skipped)
                self.assertIn("red", rag.search("red", mode="bm25").context)
                self.assertTrue(rag.index_file(path).skipped)
                self.assertEqual(rag.vector_store.count(), 1)
