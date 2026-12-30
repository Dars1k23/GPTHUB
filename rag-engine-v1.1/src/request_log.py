"""One log block per chat turn, including streamed responses."""
import json
from time import perf_counter
from uuid import uuid4


class RAGLog:
    def __init__(self, query):
        self.request_id = uuid4().hex
        self.query = query
        self.mode = "chat"
        self.top_k = 0
        self.retrieved_chunks = 0
        self.unique_documents = 0
        self.top_score = "null"
        self.retrieval_ms = 0
        self.context_tokens = 0
        self.chat_mode = None
        self.skill_search = []
        self.generation_start = None
        self.usage = None

    def record_usage(self, result, window):
        prompt = result.get("prompt_eval_count")
        generated = result.get("eval_count")
        if any(type(n) is not int or n < 0 for n in (prompt, generated)):
            return
        self.usage = {
            "prompt_tokens": prompt,
            "completion_tokens": generated,
            "total_tokens": prompt + generated,
            "context_window": window,
            "context_remaining": max(0, window - prompt - generated),
        }

    def record_search(self, result, top_k):
        self.top_k = top_k
        self.mode = result.retrieval_mode
        self.retrieved_chunks = len(result.reranked)
        document_ids = {(chunk.point.payload or {}).get("document_id") for chunk in result.reranked}
        document_ids.discard(None)
        self.unique_documents = len(document_ids)
        if result.reranked:
            score = max(chunk.retrieval_score for chunk in result.reranked)
            self.top_score = round(score, 4)
        self.retrieval_ms = round(result.timings["total"] * 1000)
        self.context_tokens = result.token_count if result.context else 0

    def start_generation(self, mode=None):
        if mode and mode != self.mode:
            if self.top_k:
                self.chat_mode = mode
                self.context_tokens = 0
            else:
                self.mode = mode
        self.generation_start = perf_counter()

    def finish(self, reason):
        generation_ms = 0
        if self.generation_start is not None:
            generation_ms = round((perf_counter() - self.generation_start) * 1000)

        lines = [
            f"request_id={self.request_id}",
            f"query={json.dumps(self.query, ensure_ascii=False)}",
            f"mode={self.mode}",
        ]
        if self.chat_mode:
            lines.append(f"chat_mode={self.chat_mode}")
        lines.extend(self.skill_search)
        if self.usage:
            lines.extend(f"{key}={value}" for key, value in self.usage.items())
        lines.extend([
            f"top_k={self.top_k}",
            f"retrieved_chunks={self.retrieved_chunks}",
            f"unique_documents={self.unique_documents}",
            f"top_score={self.top_score}",
            f"retrieval_ms={self.retrieval_ms}",
            f"context_tokens={self.context_tokens}",
            f"generation_ms={generation_ms}",
            f"finish_reason={reason}",
        ])
        print("\n".join(f"[RAG] {line}" for line in lines), flush=True)
