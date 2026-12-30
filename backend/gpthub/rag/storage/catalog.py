"""Persistent document catalog. Qdrant holds the searchable child chunks."""
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

import portalocker

from gpthub.rag.models import Chunk, Document


class IndexState:
    def __init__(self, path: Path, vocabulary_path: Path):
        self.path = path
        self.vocabulary_path = vocabulary_path
        self.lock = portalocker.Lock(str(path) + ".lock", timeout=0)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock.acquire()
        try:
            self.db = sqlite3.connect(self.path, check_same_thread=False)
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, path TEXT UNIQUE, chunk_count INTEGER,
                    document TEXT, parents TEXT
                );
                CREATE TABLE IF NOT EXISTS pending_delete (id TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS attachments (
                    path TEXT PRIMARY KEY, file_id TEXT NOT NULL, used_at INTEGER NOT NULL,
                    had_chat INTEGER NOT NULL DEFAULT 0
                );
            """)
            if not self.vocabulary_path.exists() and self.db.execute(
                "SELECT 1 FROM documents LIMIT 1"
            ).fetchone():
                raise RuntimeError("Отсутствует словарь BM25 для существующего индекса")
        except Exception:
            if hasattr(self, "db"):
                self.db.close()
            self.lock.release()
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.db.close()
        finally:
            self.lock.release()

    def retry_deletions(self, store):
        for (document_id,) in self.db.execute("SELECT id FROM pending_delete").fetchall():
            self.cleanup(store, document_id)

    def recover(self, store):
        # A crash can leave an unfinished upload or a superseded version.
        self.retry_deletions(store)
        rows = self.db.execute("SELECT * FROM documents").fetchall()
        expected = {row[0]: row[2] for row in rows}
        if expected != store.document_counts():
            raise RuntimeError(
                "Реестр документов и Qdrant расходятся. Проверьте коллекцию и каталог данных."
            )
        for _, path, count, document, parents in rows:
            yield (Path(path), count, Document(**json.loads(document)),
                   [Chunk(**parent) for parent in json.loads(parents)])

    def begin_upload(self, document_id):
        with self.db:
            self.db.execute("INSERT INTO pending_delete VALUES (?)", (document_id,))

    def touch_attachments(self, paths, now, linked):
        with self.db:
            self.db.executemany("""
                INSERT INTO attachments (path, file_id, used_at, had_chat) VALUES (?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET used_at=excluded.used_at,
                    had_chat=max(attachments.had_chat, excluded.had_chat)
            """, [(str(path), path.parent.name, now, path.parent.name in linked) for path in paths])

    def attachments(self):
        return self.db.execute(
            "SELECT path, file_id, used_at, had_chat FROM attachments"
        ).fetchall()

    def forget_attachment(self, path):
        with self.db:
            self.db.execute("DELETE FROM attachments WHERE path=?", (str(path),))

    def commit(self, document, path, count, parents, previous_id):
        with self.db:
            if previous_id:
                self._remove(previous_id)
            self.db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                (document.id, str(path), count, json.dumps(asdict(document)),
                 json.dumps([asdict(parent) for parent in parents])),
            )
            self.db.execute("DELETE FROM pending_delete WHERE id=?", (document.id,))

    def remove(self, document_id):
        with self.db:
            self._remove(document_id)

    def _remove(self, document_id):
        self.db.execute("DELETE FROM documents WHERE id=?", (document_id,))
        self.db.execute("INSERT INTO pending_delete VALUES (?)", (document_id,))

    def cleanup(self, store, document_id):
        store.delete_document(document_id)
        with self.db:
            self.db.execute("DELETE FROM pending_delete WHERE id=?", (document_id,))
