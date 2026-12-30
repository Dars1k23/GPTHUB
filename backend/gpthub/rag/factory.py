"""Shared configuration for the console chat and Open WebUI."""
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

from gpthub.rag.retrieval.bm25 import BM25Config, BM25Encoder
from gpthub.rag.context_builder import ContextBuilder, ContextConfig
from gpthub.rag.ingestion.representation import ContextualEmbeddingModel, RepresentationConfig
from gpthub.embeddings.cache import CachedEmbeddingModel
from gpthub.rag.storage.catalog import IndexState
from gpthub.rag.ingestion.loaders import LOADERS
from gpthub.rag.engine import RAGConfig, RAGEngine
from gpthub.rag.retrieval.tokenizer import LexicalTokenizer
from gpthub.rag.storage.qdrant import VectorStore
from gpthub.rag.storage.vocabulary import Vocabulary


@contextmanager
def open_engine(*, collection=None, data_dir=None, base=None, tokenizer=None):
    url = os.getenv("QDRANT_URL")
    collection = collection or os.getenv("RAG_COLLECTION", "gpthub_rag_v11")
    data = Path(os.getenv("RAG_DATA_DIR", "data"))
    with ExitStack() as stack:
        state = None
        vocabulary_path = None
        if url:
            if not collection or Path(collection).name != collection or collection in (".", ".."):
                raise ValueError("Некорректное имя коллекции")
            directory = data_dir or data / collection
            vocabulary_path = directory / "vocabulary.sqlite3"
            state = stack.enter_context(IndexState(directory / "catalog.sqlite3", vocabulary_path))

            data = directory
        if base is None:
            from gpthub.embeddings.model import EmbeddingModel
            base = EmbeddingModel()
        cache = stack.enter_context(CachedEmbeddingModel(base, data / "embedding_cache.sqlite3"))
        embedding = ContextualEmbeddingModel(cache, RepresentationConfig("section"), tokenizer=tokenizer)
        vocabulary = stack.enter_context(Vocabulary(vocabulary_path))
        store = stack.enter_context(VectorStore(
            embedding.dimension, collection_name=collection, url=url,
            api_key=os.getenv("QDRANT_API_KEY"),
        ))
        bm25 = BM25Encoder(LexicalTokenizer(), vocabulary, BM25Config(k1=1.5, b=0.25, avgdl=150))
        builder = ContextBuilder(embedding.tokenizer, ContextConfig(max_context_tokens=4096))
        config = RAGConfig(
            chunk_size=256, overlap=32, parent_size=1024, candidate_k=60,
            retrieval_k=60, reranker_k=10, search_mode="router",
        )
        yield RAGEngine(embedding, bm25, store, None, builder, config, state=state)


def corpus_files(root: Path):
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in LOADERS
        and not path.is_symlink() and path.resolve().is_relative_to(root.resolve())
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    )


def index_corpus(engine, root: Path):
    files = corpus_files(root)
    print(f"Индексация {len(files)} документов", flush=True)
    for path in files:
        try:
            engine.index_file(path)
        except Exception as error:
            if engine.state is not None:
                raise RuntimeError(f"Ошибка индексации {path.name}") from error
            print(f"Ошибка индексации {path.name}: {error}", flush=True)
