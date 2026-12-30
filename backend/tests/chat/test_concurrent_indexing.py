import tempfile
import unittest
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event, RLock
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from gpthub.chat.user_indexes import ActiveIndex, UserIndexes


class ConcurrentIndexingTests(unittest.TestCase):
    def test_chat_and_search_continue_while_a_file_is_indexed(self):
        started = Event()
        release = Event()
        first, second = uuid4(), uuid4()
        with tempfile.TemporaryDirectory() as root:
            indexes = UserIndexes.__new__(UserIndexes)
            indexes.root = Path(root).resolve()
            indexes.writer = ThreadPoolExecutor(max_workers=1)
            indexes.active = OrderedDict()
            for uid in (first, second):
                (indexes.root / str(uid)).mkdir()
                engine = Mock(index_lock=RLock(), documents={"old": object()})
                indexes.active[uid] = ActiveIndex(ExitStack(), engine)
            a = indexes.active[first].engine
            b = indexes.active[second].engine

            def slow_index(path):
                started.set()
                self.assertTrue(release.wait(5))
                return SimpleNamespace(document_id="new")

            a.index_file.side_effect = slow_index
            b.search.return_value = SimpleNamespace(
                context="[S1] private.md", retrieval_mode="dense",
                reranked=[SimpleNamespace(retrieval_score=0.8)],
            )
            (indexes.root / str(first) / "new.md").write_text("new document")
            try:
                self.assertEqual(indexes.schedule(first, []), [])
                self.assertTrue(started.wait(2))
                self.assertEqual(indexes.schedule(second, []), [])
                self.assertEqual(indexes.search(first, "Привет!", [], []), ("", "chat"))
                self.assertEqual(indexes.search(second, "Какая дата?", [], []),
                                 ("[S1] private.md", "dense"))
                indexes.schedule(first, [])
                self.assertEqual(a.index_file.call_count, 1)
                self.assertTrue(indexes.active[first].running())
            finally:
                release.set()
                indexes.close()
