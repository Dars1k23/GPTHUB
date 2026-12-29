from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from threading import RLock
from typing import Any, TYPE_CHECKING

from .models import Document, Chunk
from .loaders import load_document
from .chunking import chunk_document, hierarchical_chunking
from .context_builder import ContextBuilder

if TYPE_CHECKING:
    from .embeddings import EmbeddingModel
    from .bm25 import BM25Encoder
    from .vector_store import VectorStore
    from .index_state import IndexState
    from .reranker import BaseReranker, RerankedResult
from .query_router import QueryRouter
from .retrieval_fusion import rank_point_documents, select_chunks


@dataclass(frozen=True)
class RAGConfig:
    chunk_size: int = 384
    overlap: int = 48
    chunking_strategy: str = "auto"

    hierarchical: bool = True
    parent_size: int = 1024

    candidate_k: int = 50
    retrieval_k: int = 30
    reranker_k: int = 10
    search_mode: str = "router"

    def __post_init__(self):

        if self.search_mode not in {"router", "dense", "bm25", "rrf", "hybrid"}:
            raise ValueError("Unknown search_mode")

        if self.chunk_size <= 0:
            raise ValueError("chunk_size должен быть > 0")

        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("Некорректный overlap")

        if self.parent_size < self.chunk_size:
            raise ValueError("parent_size меньше chunk_size")

        if not (self.candidate_k >= self.retrieval_k >= self.reranker_k > 0):
            raise ValueError("Некорректные параметры поиска")


@dataclass
class IndexResult:
    document_id: str
    filename: str
    content_hash: str
    chunk_count: int

    skipped: bool = False

    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class SearchResult:
    query: str
    context: str
    references: Any
    reranked: list[RerankedResult]
    token_count: int
    timings: dict[str, float] = field(default_factory=dict)
    retrieval_mode: str = ""
    requested_mode: str = ""
    route_reason: str = ""
    fallback: bool = False
    reranker_applied: bool = False


@dataclass
class RetrievalResult:
    points: list
    requested_mode: str
    selected_mode: str
    reason: str
    fallback: bool
    timings: dict[str, float]


@dataclass
class IndexedDocument:
    document: Document
    path: Path
    chunk_count: int
    parent_ids: list[str]


class RAGEngine:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        bm25_encoder: BM25Encoder,
        vector_store: VectorStore,
        reranker: BaseReranker | None,
        context_builder: ContextBuilder,
        config: RAGConfig | None = None,
        state: IndexState | None = None,
    ):

        self.embedding_model = embedding_model
        self.bm25_encoder = bm25_encoder
        self.vector_store = vector_store
        self.reranker = reranker
        self.context_builder = context_builder

        self.config = config or RAGConfig()
        self.state = state
        self.query_router = QueryRouter()
        self.index_lock = RLock()

        if self.embedding_model.dimension != self.vector_store.dimension:
            raise ValueError("Размерности embedding model и VectorStore не совпадают")

        self.documents: dict[str, IndexedDocument] = {}

        self.path_index: dict[Path, str] = {}

        self.hash_index: dict[str, str] = {}

        self.parents: dict[str, Chunk] = {}
        self.context_builder.parent_lookup = self.get_parent
        if self.state is not None:
            for path, count, document, parents in self.state.recover(self.vector_store):
                self._register(document, path, count, parents)

    def get_parent(self, parent_id: str) -> Chunk | None:

        return self.parents.get(parent_id)

    def index_file(
        self,
        path: str | Path,
    ) -> IndexResult:

        total_start = perf_counter()
        timings: dict[str, float] = {}

        path = Path(path).expanduser().resolve()

        # 1. Загрузка документа

        start = perf_counter()

        document = load_document(path)

        timings["loading"] = perf_counter() - start

        # 2. Проверка дубликатов

        existing_id = self.hash_index.get(document.content_hash)

        if existing_id is not None:
            existing = self.documents[existing_id]

            timings["total"] = perf_counter() - total_start

            return IndexResult(
                document_id=existing_id,
                filename=document.filename,
                content_hash=document.content_hash,
                chunk_count=existing.chunk_count,
                skipped=True,
                timings=timings,
            )

        previous_id = self.path_index.get(path)

        # 3. Чанкинг

        start = perf_counter()

        tokenizer = self.context_builder.tokenizer or self.embedding_model.model.tokenizer

        parents: list[Chunk] = []

        if self.config.hierarchical:
            hierarchy = hierarchical_chunking(
                document,
                parent_size=self.config.parent_size,
                child_size=self.config.chunk_size,
                overlap=self.config.overlap,
                tokenizer=tokenizer,
                strategy=self.config.chunking_strategy,
            )

            chunks = hierarchy.children
            parents = hierarchy.parents

        else:
            chunks = chunk_document(
                document,
                chunk_size=self.config.chunk_size,
                overlap=self.config.overlap,
                strategy=self.config.chunking_strategy,
                tokenizer=tokenizer,
            )

        timings["chunking"] = perf_counter() - start

        if not chunks:
            raise ValueError(f"Документ не содержит чанков: {path}")

        # 4. Дополнительные метаданные

        for chunk in chunks:
            chunk.metadata["path"] = str(path)

            chunk.metadata["content_hash"] = document.content_hash

        for parent in parents:
            parent.metadata["path"] = str(path)

            parent.metadata["content_hash"] = document.content_hash

        # 5. Dense embeddings

        start = perf_counter()

        dense_vectors = self.embedding_model.embed_chunks(chunks)

        timings["dense_encoding"] = perf_counter() - start

        # 6. Sparse embeddings

        start = perf_counter()
        sparse_vectors = self.bm25_encoder.encode_chunks(chunks)

        timings["sparse_encoding"] = perf_counter() - start

        start = perf_counter()
        # Only the short publication phase needs exclusive access to the index.
        with self.index_lock:
            self._publish(document, path, previous_id, chunks, parents, dense_vectors, sparse_vectors)
        timings["vector_storage"] = perf_counter() - start
        timings["total"] = perf_counter() - total_start

        return IndexResult(
            document_id=document.id,
            filename=document.filename,
            content_hash=document.content_hash,
            chunk_count=len(chunks),
            timings=timings,
        )

    def _publish(self, document, path, previous_id, chunks, parents, dense_vectors, sparse_vectors):
        if self.state is not None:
            self.state.begin_upload(document.id)
        try:
            self.vector_store.add_chunks(
                chunks=chunks,
                dense_vectors=dense_vectors,
                sparse_vectors=sparse_vectors,
            )
            if self.state is not None:
                self.state.commit(document, path, len(chunks), parents, previous_id)

        except Exception:
            # Удаляем частично записанный документ.

            self._cleanup(document.id)

            raise

        # 8. Удаление предыдущей версии

        if previous_id is not None and self.state is None:
            try:
                self.delete_document(previous_id)

            except Exception:
                self.vector_store.delete_document(document.id)

                raise

        # 9. Регистрация документа

        if previous_id is not None and self.state is not None:
            self._forget(previous_id)
        self._register(document, path, len(chunks), parents)
        if previous_id is not None and self.state is not None:
            self._cleanup(previous_id)

    def retrieve(
        self, query: str, *, mode: str | None = None,
        top_k: int | None = None, document_id: str | None = None,
    ) -> RetrievalResult:
        """Retrieve candidates without reranking or constructing context."""
        if not query.strip():
            raise ValueError("Пустой запрос")
        mode = self.config.search_mode if mode is None else mode
        limit = self.config.retrieval_k if top_k is None else top_k
        if limit <= 0:
            raise ValueError("Некорректный top_k")
        if mode not in {"router", "dense", "bm25", "rrf", "hybrid"}:
            raise ValueError("Unknown search_mode")
        start_total = perf_counter()
        timings = {"dense_query": 0.0, "sparse_query": 0.0, "retrieval": 0.0}
        depth = max(self.config.candidate_k, limit) if mode in {"rrf", "hybrid"} else limit

        def dense_query():
            start = perf_counter()
            vector = self.embedding_model.embed_query(query)
            timings["dense_query"] += perf_counter() - start
            return vector

        def sparse_query():
            start = perf_counter()
            vector = self.bm25_encoder.encode_query(query)
            timings["sparse_query"] += perf_counter() - start
            return vector

        def dense():
            vector = dense_query()
            start = perf_counter()
            points = self.vector_store.search_dense(vector, top_k=depth,
                                                    document_id=document_id)
            timings["retrieval"] += perf_counter() - start
            return points

        def bm25():
            vector = sparse_query()
            start = perf_counter()
            points = self.vector_store.search_sparse(vector, top_k=depth,
                                                     document_id=document_id)
            timings["retrieval"] += perf_counter() - start
            return points

        requested = selected = mode
        reason, fallback = "explicit_mode", False
        if mode == "router":
            result = self.query_router.retrieve(query, dense=dense, bm25=bm25)
            points = result.points
            requested, selected = result.requested, result.selected
            reason, fallback = result.reason, result.fallback
        elif mode == "dense":
            points = dense()
        elif mode == "bm25":
            points = bm25()
        elif mode == "rrf":
            d, s = dense(), bm25()
            start = perf_counter()
            ranked = rank_point_documents(d, s, dense_weight=.5, rrf_k=10)
            points = select_chunks(ranked, d, s, max_documents=limit,
                                   chunks_per_document=1, dense_weight=.5, rrf_k=10)
            timings["retrieval"] += perf_counter() - start
        else:
            d, s = dense_query(), sparse_query()
            start = perf_counter()
            points = self.vector_store.search_hybrid(
                dense_query=d, sparse_query=s, top_k=limit,
                candidate_k=depth, document_id=document_id,
            )
            timings["retrieval"] += perf_counter() - start
        timings["total"] = perf_counter() - start_total
        return RetrievalResult(points, requested, selected, reason, fallback, timings)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        document_id: str | None = None,
        score_threshold: float | None = None,
        *,
        mode: str | None = None,
    ) -> SearchResult:

        if not query.strip():
            raise ValueError("Пустой запрос")
        if top_k is None:
            top_k = self.config.reranker_k
        if not 0 < top_k <= self.config.retrieval_k:
            raise ValueError("Некорректный top_k")
        if self.reranker is None and score_threshold is not None:
            raise ValueError("score_threshold refers to reranker scores; reranker is disabled")

        total_start = perf_counter()
        result = self.retrieve(query, mode=mode, document_id=document_id)
        timings = dict(result.timings)
        start = perf_counter()
        if self.reranker is not None:
            reranked = self.reranker.rerank(
                query=query, candidates=result.points, top_k=top_k,
                score_threshold=score_threshold,
            )
        else:
            from .reranker import RerankedResult
            # ContextBuilder consumes RerankedResult; preserve retrieval order
            # and score (not a calibrated neural reranker score).
            reranked = [
                RerankedResult(point=p, retrieval_score=float(p.score),
                               reranker_score=float(p.score), original_rank=i, rank=i)
                for i, p in enumerate(result.points[:top_k], 1)
            ]
        timings["reranking"] = perf_counter() - start
        start = perf_counter()
        context = self.context_builder.build(reranked)
        timings["context_building"] = perf_counter() - start
        timings["total"] = perf_counter() - total_start
        return SearchResult(
            query=query, context=context.text, references=context.references,
            reranked=reranked, token_count=context.token_count, timings=timings,
            retrieval_mode=result.selected_mode, requested_mode=result.requested_mode,
            route_reason=result.reason, fallback=result.fallback,
            reranker_applied=self.reranker is not None,
        )

    def _register(self, document, path, count, parents):
        self.parents.update({parent.id: parent for parent in parents})
        self.documents[document.id] = IndexedDocument(
            document=document, path=path, chunk_count=count,
            parent_ids=[parent.id for parent in parents],
        )
        self.path_index[path] = document.id
        self.hash_index[document.content_hash] = document.id

    def _cleanup(self, document_id):
        if self.state is None:
            self.vector_store.delete_document(document_id)
        else:
            self.state.cleanup(self.vector_store, document_id)

    def delete_document(
        self,
        document_id: str,
    ) -> bool:

        if document_id not in self.documents:
            return False

        if self.state is not None:
            self.state.remove(document_id)
            self._forget(document_id)
            self._cleanup(document_id)
        else:
            self._cleanup(document_id)
            self._forget(document_id)
        return True

    def _forget(self, document_id):
        entry = self.documents.pop(document_id)

        for parent_id in entry.parent_ids:
            self.parents.pop(parent_id, None)

        self.path_index.pop(entry.path, None)

        self.hash_index.pop(
            entry.document.content_hash,
            None,
        )

    def list_documents(self) -> list[IndexedDocument]:

        return list(self.documents.values())

    def stats(self) -> dict:

        return {
            "documents": len(self.documents),
            "chunks": self.vector_store.count(),
            "parents": len(self.parents),
            "vocabulary_size": len(self.bm25_encoder.vocabulary),
            "embedding_model": (self.embedding_model.model_name),
            "embedding_dimension": (self.embedding_model.dimension),
            "reranker_model": (self.reranker.model_name if self.reranker is not None else None),
            "search_mode": self.config.search_mode,
        }
