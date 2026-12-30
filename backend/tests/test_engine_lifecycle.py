"""Жизненный цикл документов на временных SQLite и локальном Qdrant.

Из test_index_state берём движок с двухмерными тестовыми векторами.
Сетевые сервисы, ключи и загрузка весов не нужны.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.rag.test_index_state import engine


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.a = self.root / "a.txt"
        self.b = self.root / "b.txt"
        self.a.write_text("Москва PINE_123", encoding="utf-8")
        self.b.write_text("Петербург OAK_456", encoding="utf-8")

    def test_replace_with_duplicate(self):
        """Изменённый A получает собственную версию, даже когда совпадает с B."""
        with engine(self.root) as rag:
            old = rag.index_file(self.a)
            other = rag.index_file(self.b)
            self.a.write_bytes(self.b.read_bytes())
            new = rag.index_file(self.a)

            self.assertFalse(new.skipped)
            self.assertEqual(new.content_hash, other.content_hash)
            self.assertNotEqual(new.document_id, other.document_id)
            self.assertNotIn(old.document_id, rag.documents)
            self.assertEqual(len(rag.documents), 2)
            self.assertTrue(rag.index_file(self.a).skipped)
            self.assertEqual(rag.vector_store.count(), 2)

        with engine(self.root) as rag:
            self.assertEqual(rag.path_index, {
                self.a: new.document_id,
                self.b: other.document_id,
            })
            self.assertNotIn("Москва", rag.search("PINE_123", mode="bm25").context)
            for path, doc_id in rag.path_index.items():
                result = rag.search("OAK_456", mode="bm25", document_id=doc_id)
                self.assertIn("Петербург", result.context)
                self.assertIn(path.name, result.context)

    def test_delete_one_duplicate(self):
        """Снятие одной копии с публикации не влияет на вторую."""
        self.b.write_bytes(self.a.read_bytes())
        with engine(self.root) as rag:
            first = rag.index_file(self.a)
            second = rag.index_file(self.b)
            self.assertNotEqual(first.document_id, second.document_id)
            self.assertTrue(rag.delete_document(first.document_id))
            self.assertFalse(rag.delete_document(first.document_id))
            self.assertIn(second.document_id, rag.documents)
            with patch.object(rag.embedding_model, "embed_query", return_value=[1., 0.], create=True):
                hits = rag.retrieve("Москва", mode="dense").points
            self.assertEqual([p.payload["document_id"] for p in hits], [second.document_id])

        with engine(self.root) as rag:
            self.assertEqual(rag.path_index, {self.b: second.document_id})
            self.assertIn("b.txt", rag.search("PINE_123", mode="bm25").context)

    def test_unpublished_points_excluded(self):
        """После сбоя удаления старая точка физически есть, но её нельзя выдавать."""
        with engine(self.root) as rag:
            first = rag.index_file(self.a)
            second = rag.index_file(self.b)
            with patch.object(rag.vector_store, "delete_document", side_effect=OSError("сбой")):
                with self.assertRaises(OSError):
                    rag.delete_document(first.document_id)

            self.assertEqual(rag.vector_store.count(), 2)
            self.assertNotIn(first.document_id, rag.documents)
            self.assertEqual(rag.retrieve("Москва", document_id=first.document_id).points, [])
            self.assertNotIn("Москва", rag.search("PINE_123", mode="bm25").context)

            # Dense-вектор преднамеренно одинаковый у обоих файлов.
            with patch.object(rag.embedding_model, "embed_query", return_value=[1., 0.], create=True):
                for mode in ("dense", "router", "hybrid", "rrf"):
                    with self.subTest(mode=mode):
                        result = rag.retrieve("PINE_123", mode=mode, top_k=1)
                        self.assertEqual(
                            [p.payload["document_id"] for p in result.points],
                            [second.document_id],
                        )
                        if mode == "router":
                            self.assertTrue(result.fallback)

        # При открытии SQLite повторяет незавершённое удаление.
        with engine(self.root) as rag:
            self.assertEqual(rag.vector_store.document_counts(), {second.document_id: 1})

    def test_last_document_deleted(self):
        """Пустой каталог запрещает поиск даже при оставшихся точках в Qdrant."""
        with engine(self.root) as rag:
            doc = rag.index_file(self.a)
            with patch.object(rag.vector_store, "delete_document", side_effect=OSError("сбой")):
                with self.assertRaises(OSError):
                    rag.delete_document(doc.document_id)
            self.assertEqual(rag.vector_store.count(), 1)
            for mode in ("dense", "bm25", "router", "hybrid", "rrf"):
                with self.subTest(mode=mode):
                    result = rag.retrieve("PINE_123", mode=mode)
                    self.assertEqual(result.points, [])
                    self.assertFalse(result.fallback)
                    self.assertEqual(result.reason, "no_active_documents")

    def test_failed_publication_preserves_previous_version(self):
        """Ошибка фиксации новой версии оставляет прежнюю доступной для поиска."""
        with engine(self.root) as rag:
            old = rag.index_file(self.a)
            self.a.write_bytes(self.b.read_bytes())
            with patch.object(rag.state, "commit", side_effect=OSError("сбой записи")):
                with self.assertRaises(OSError):
                    rag.index_file(self.a)
            self.assertEqual(rag.path_index[self.a], old.document_id)
            self.assertEqual(rag.vector_store.document_counts(), {old.document_id: 1})
            self.assertIn("Москва", rag.search("PINE_123", mode="bm25").context)

    def test_multiple_file_filter(self):
        """Проверяем пересечение фильтра со списком реально опубликованных ID."""
        with engine(self.root) as rag:
            first = rag.index_file(self.a)
            second = rag.index_file(self.b)
            scope = [first.document_id, second.document_id, "missing", first.document_id]
            with patch.object(rag.embedding_model, "embed_query", return_value=[1., 0.], create=True):
                hits = rag.retrieve("Города", document_id=scope, mode="dense").points
            self.assertCountEqual(
                [p.payload["document_id"] for p in hits],
                [first.document_id, second.document_id],
            )


if __name__ == "__main__":
    unittest.main()
