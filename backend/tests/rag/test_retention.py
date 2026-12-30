import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from gpthub.rag.storage.retention import expire_documents
from tests.rag.test_index_state import engine


class RetentionTests(unittest.TestCase):
    def test_expiry_deleted_chat_and_missing_file(self):
        ttl = 30 * 86400
        now = 100 * 86400
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            corpus = root / "files"
            corpus.mkdir()
            note = corpus / "note.txt"
            note.write_text("A permanent document")
            missing = corpus / "missing.txt"
            missing.write_text("A removed document")
            files = []
            for name in ("active", "expired", "orphan", "temporary"):
                path = corpus / "attachments" / str(uuid4()) / (name + ".txt")
                path.parent.mkdir(parents=True)
                path.write_text(name)
                files.append(path)
            active, expired, orphan, temporary = files
            linked = {p.parent.name for p in (active, expired, orphan)}
            with engine(root) as rag:
                for path in (note, missing, *files):
                    rag.index_file(path)
                rag.state.touch_attachments(files, now - ttl, linked)
                rag.state.touch_attachments([active, orphan, temporary], now - 60, linked)
                missing.unlink()
            with engine(root) as rag:
                rag.embedding_model = SimpleNamespace(clear_cache=lambda: None)
                removed = expire_documents(rag, corpus, linked - {orphan.parent.name}, now, ttl)
                self.assertEqual(removed, {missing, expired, orphan})
                self.assertTrue(note.exists())
                self.assertTrue(temporary.exists())
                self.assertTrue(active.exists())
                self.assertFalse(orphan.exists())
                self.assertFalse(expired.exists())
                self.assertEqual(rag.vector_store.count(), 3)
            with engine(root) as rag:
                self.assertEqual(set(rag.path_index), {note, active, temporary})
                self.assertEqual(expire_documents(rag, corpus, linked, now, ttl), set())
