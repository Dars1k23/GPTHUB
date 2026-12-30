import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from src.chat_context import chat_context
from src.generator import OllamaGenerator


class ChatContextTests(unittest.TestCase):
    def setUp(self):
        self.engine = Mock(documents={"doc": object()})
        self.engine.search.return_value = SimpleNamespace(
            context="[S1] notes.md", retrieval_mode="dense",
            reranked=[SimpleNamespace(retrieval_score=0.25)],
        )

    def test_empty_collection_and_greeting(self):
        self.assertEqual(chat_context(self.engine, "Привет!", []), ("", "chat"))
        self.engine.documents = {}
        self.assertEqual(chat_context(self.engine, "Как работает Python?", []), ("", "chat"))
        self.assertEqual(chat_context(self.engine, "Что в моих заметках?", []), ("", "empty_index"))
        self.engine.search.assert_not_called()

    def test_relevance_and_explicit_request(self):
        self.assertEqual(chat_context(self.engine, "Как работает Python?", []), ("", "chat"))
        self.assertEqual(chat_context(self.engine, "Что в документах?", [])[1], "dense")
        self.engine.search.return_value.reranked[0].retrieval_score = 0.7
        self.assertEqual(chat_context(self.engine, "Кто принимает контейнер?", [])[1], "dense")
        self.engine.search.return_value.retrieval_mode = "bm25"
        self.engine.search.return_value.reranked[0].retrieval_score = 0.1
        self.assertEqual(chat_context(self.engine, "QZ-7419", [])[1], "bm25")

    def test_visualization_uses_documents_only_when_requested(self):
        query = "Вызови `render_visualization` и покажи график y = ax²"
        self.assertEqual(chat_context(self.engine, query, []), ("", "chat"))
        self.engine.search.assert_not_called()
        self.assertEqual(chat_context(self.engine, query, [], ["doc"])[1], "dense")
        self.engine.search.assert_called_once_with(query, top_k=10, document_id=["doc"])
        self.assertEqual(chat_context(self.engine, query + " по моим документам", [])[1], "dense")

    def test_follow_up_and_history(self):
        history = [
            {"role": "user", "content": "Кто принимает контейнер?"},
            {"role": "assistant", "content": "Инна [S1]"},
        ]
        context, mode = chat_context(self.engine, "А кто его проверяет?", history)
        self.assertEqual(mode, "dense")
        self.engine.search.assert_called_once_with("Кто принимает контейнер?\nА кто его проверяет?", top_k=10)
        payload = OllamaGenerator().payload("А кто его проверяет?", context, history=history)
        self.assertEqual(payload["messages"][1:-1], history)
        self.assertIn("[S1]", payload["messages"][-1]["content"])
