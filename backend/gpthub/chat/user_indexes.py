"""Private collections and local state, selected solely by the verified account ID."""

import base64
import os
import tempfile
import time
import logging
from collections import OrderedDict
from contextlib import ExitStack
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

from gpthub.chat.retrieval_policy import chat_context, chat_only
from gpthub.rag.factory import corpus_files, open_engine
from gpthub.rag.ingestion.loaders import LOADERS
from gpthub.rag.storage.retention import expire_documents


log = logging.getLogger(__name__)


def save_attachments(corpus, attachments):
    paths = []
    for file in attachments:
        name = file["name"]
        if (
            not name
            or name.startswith(".")
            or Path(name).name != name
            or "\\" in name
            or Path(name).suffix.lower() not in LOADERS
        ):
            raise ValueError("Неподдерживаемое вложение")
        directory = corpus / "attachments" / str(UUID(file["id"]))
        if (
            not directory.resolve().is_relative_to(corpus)
            or directory.resolve() != directory
        ):
            raise ValueError("Недопустимый путь к вложению")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = directory / name
        if path.is_symlink():
            raise ValueError("Недопустимый путь к вложению")
        raw = base64.b64decode(file["data"], validate=True)
        if not raw:
            raise ValueError("Пустое вложение")
        if not path.exists() or path.read_bytes() != raw:
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
                tmp.write(raw)
            Path(tmp.name).replace(path)
        paths.append(path)
    return paths


@dataclass
class ActiveIndex:
    stack: ExitStack
    engine: object
    jobs: dict[Path, tuple[int, Future]] = field(default_factory=dict)

    def running(self):
        return any(not job.done() for _, job in self.jobs.values())


class UserIndexes:
    """The chat worker owns the registry. One background writer publishes new documents."""

    def __init__(self):
        self.root = Path(os.environ["RAG_CORPUS"]).resolve()
        self.data = Path(os.environ["RAG_DATA_DIR"]).resolve()
        self.prefix = os.environ["RAG_COLLECTION"]
        if not self.prefix.isascii() or not self.prefix.replace("_", "").isalnum():
            raise ValueError("Invalid collection prefix")
        if not os.environ["QDRANT_URL"] or not os.environ["QDRANT_API_KEY"]:
            raise ValueError("Qdrant authentication is required")
        self.password = Path("/run/secrets/rag_db").read_text().strip()
        self.ttl = int(os.getenv("RAG_ATTACHMENT_TTL_DAYS", "30")) * 86400
        if self.ttl <= 0:
            raise ValueError("RAG_ATTACHMENT_TTL_DAYS must be positive")
        from gpthub.embeddings.model import EmbeddingModel

        self.base = EmbeddingModel(batch_size=4)
        self.tokenizer = deepcopy(self.base.model.tokenizer)
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-index")
        self.active = OrderedDict()

    def connect(self, database):
        import psycopg

        return psycopg.connect(
            host="db",
            dbname=database,
            user="gpthub_rag",
            password=self.password,
            connect_timeout=5,
        )

    def linked_files(self, user_id):
        with self.connect("openwebui") as db:
            rows = db.execute(
                "SELECT file_id FROM public.rag_chat_files WHERE user_id = %s",
                (str(user_id),),
            )
            return {row[0] for row in rows}

    def register(self, user_id: UUID):
        collection = f"{self.prefix}_{user_id.hex}"
        directory = self.data / collection
        with self.connect("gpthub_rag") as db:
            db.execute(
                "INSERT INTO public.rag_users (user_id, collection_name, data_dir) "
                "VALUES (%s, %s, %s) ON CONFLICT (user_id) DO NOTHING",
                (user_id, collection, str(directory)),
            )
            row = db.execute(
                "SELECT collection_name, data_dir FROM public.rag_users WHERE user_id = %s",
                (user_id,),
            ).fetchone()
        if row != (collection, str(directory)):
            raise RuntimeError("Account mapping is inconsistent")
        return collection, directory

    def _open(self, user_id, corpus):
        collection, directory = self.register(user_id)
        corpus.mkdir(mode=0o700, exist_ok=True)
        if corpus.resolve() != corpus or directory.resolve() != directory:
            raise RuntimeError("Unexpected account directory")
        if len(self.active) >= 8:
            for uid, active in list(self.active.items()):
                if not active.running():
                    self.active.pop(uid).stack.close()
                    break
        with ExitStack() as stack:
            engine = stack.enter_context(
                open_engine(
                    collection=collection,
                    data_dir=directory,
                    base=self.base,
                    tokenizer=self.tokenizer,
                )
            )
            return ActiveIndex(stack.pop_all(), engine)

    def _active_index(self, user_id: UUID):
        # Пока HTTP-запрос ждал Future, другой пользователь мог вытеснить
        # уже готовый индекс из кэша. Восстанавливаем его из каталога.
        corpus = self.root / str(user_id)
        if user_id not in self.active:
            self.active[user_id] = self._open(user_id, corpus)
        self.active.move_to_end(user_id)
        return self.active[user_id]

    def schedule(self, user_id: UUID, attachments):
        corpus = self.root / str(user_id)
        active = self._active_index(user_id)
        if corpus.resolve() != corpus:
            raise RuntimeError("Unexpected corpus location")
        paths = save_attachments(corpus, attachments)
        if paths:
            linked = self.linked_files(user_id)
            with active.engine.index_lock:
                active.engine.state.touch_attachments(paths, int(time.time()), linked)
        files = corpus_files(corpus)
        for path in files:
            stamp = path.stat().st_mtime_ns
            old = active.jobs.get(path)
            if old and old[0] == stamp and not (old[1].done() and old[1].exception()):
                continue
            active.jobs[path] = (
                stamp,
                self.writer.submit(active.engine.index_file, path),
            )
        # Requests wait only for their own attachments. A normal chat can
        # continue using the last published index while new files are prepared.
        return [active.jobs[path][1] for path in paths]

    def cleanup(self):
        """Check registered accounts, including those without an active chat."""
        with self.connect("gpthub_rag") as db:
            accounts = db.execute(
                "SELECT user_id, data_dir FROM public.rag_users"
            ).fetchall()
        for user_id, directory in accounts:
            corpus = self.root / str(user_id)
            if not corpus.is_dir() or corpus.resolve() != corpus:
                continue
            if not (Path(directory) / "catalog.sqlite3").is_file():
                continue
            active = self.active.get(user_id)
            if active and active.running():
                continue
            try:
                linked = self.linked_files(user_id)
                if active is None:
                    active = self._open(user_id, corpus)
                    self.active[user_id] = active
                removed = expire_documents(
                    active.engine, corpus, linked, int(time.time()), self.ttl
                )
                for path in removed:
                    active.jobs.pop(path, None)
                if removed:
                    log.info("RAG retention removed %d paths", len(removed))
            except Exception:
                log.exception("RAG cleanup failed, retrying on next pass")

    def search(
        self,
        user_id,
        query,
        history,
        document_ids,
        request_log=None,
        *,
        structured=False,
    ):

        empty_context = None if structured else ""

        if chat_only(query):
            if request_log is not None:
                request_log.record_decision(
                    "chat",
                    "chat_only",
                )

            return empty_context, "chat"

        active = self._active_index(user_id)

        with active.engine.index_lock:
            result = chat_context(
                active.engine,
                query,
                history,
                document_ids,
                log=request_log,
                structured=structured,
            )

        if (
            not document_ids
            and result[1] in ("empty_index", "no_match")
            and active.running()
        ):
            if request_log is not None:
                request_log.record_decision(
                    "indexing",
                    "indexing_in_progress",
                )

            return empty_context, "indexing"

        return result

    def close(self):
        self.writer.shutdown(wait=True, cancel_futures=True)
        for active in self.active.values():
            active.stack.close()
        self.active.clear()
