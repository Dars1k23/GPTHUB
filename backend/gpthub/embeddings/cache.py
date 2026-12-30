"""Persistent cache of exact dense encoder inputs."""

from dataclasses import dataclass, asdict
from hashlib import sha256
from importlib.metadata import version, PackageNotFoundError
import inspect
import json
from pathlib import Path
import re
import sqlite3
import warnings
from uuid import uuid4

import numpy as np


CACHE_VERSION = 1


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def model_namespace(base, revision=None):
    """Fingerprint model identity and encoder configuration."""

    model = base.model

    config = (
        getattr(
            getattr(model[0], "auto_model", None),
            "config",
            None,
        )
        if hasattr(model, "__getitem__")
        else None
    )

    commit = getattr(config, "_commit_hash", None)

    if not commit:
        location = str(getattr(config, "_name_or_path", ""))

        match = re.search(
            r"[\\/]snapshots[\\/]([0-9a-f]{40})(?:[\\/]|$)",
            location,
        )

        commit = match.group(1) if match else None

    model_revision = getattr(base, "revision", None)

    pinned_commit = (
        model_revision
        if isinstance(model_revision, str)
        and re.fullmatch(r"[0-9a-f]{40}", model_revision)
        else None
    )

    if commit and pinned_commit and commit != pinned_commit:
        raise ValueError(
            "Загруженная ревизия модели не совпадает с зафиксированной ревизией"
        )

    commit = commit or pinned_commit

    if revision is None:
        revision = model_revision if pinned_commit else None

    if not commit and not revision:
        warnings.warn(
            "Unknown model revision: cache reuse limited to this session.",
            RuntimeWarning,
        )

        revision = str(uuid4())

    try:
        implementation = sha256(inspect.getsource(type(base)).encode()).hexdigest()

    except (OSError, TypeError):
        implementation = f"{type(base).__module__}.{type(base).__qualname__}"

    fields = {
        "schema": CACHE_VERSION,
        "model": base.model_name,
        "commit": commit,
        "revision": revision,
        "dimension": base.dimension,
        "max_seq_length": getattr(model, "max_seq_length", None),
        "device": str(getattr(base, "device", None)),
        "dtype": str(getattr(model, "dtype", None)),
        "batch_size": getattr(base, "batch_size", None),
        "implementation": implementation,
        "document_prompt": "",
        "packages": {
            p: _version(p)
            for p in (
                "sentence-transformers",
                "transformers",
                "torch",
                "tokenizers",
            )
        },
    }

    return sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


@dataclass
class CacheStats:
    requests: int = 0
    disk_hits: int = 0
    encoded: int = 0
    duplicate_inputs: int = 0


class CachedEmbeddingModel:
    """Persistent SQLite cache of float32 embeddings."""

    def __init__(self, base, path, *, revision=None):
        self.base = base
        self.namespace = model_namespace(base, revision)
        self.stats = CacheStats()

        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)

        # The background writer alone uses the cache. Queries go to the base model.
        self._db = sqlite3.connect(path, timeout=30, check_same_thread=False)

        self._db.execute("PRAGMA journal_mode=WAL")

        self._db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings "
            "(namespace TEXT, digest TEXT, vector BLOB NOT NULL, "
            "PRIMARY KEY(namespace, digest))"
        )

        self._db.commit()

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _key(self, text):
        return sha256(text.encode("utf-8")).hexdigest()

    def _decode(self, blob):
        if len(blob) != self.dimension * 4:
            return None

        vector = np.frombuffer(blob, dtype="<f4")

        if not np.isfinite(vector).all():
            return None

        if not np.any(vector):
            return None

        return vector

    def embed_texts(self, texts):
        texts = list(texts)

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        keys = [self._key(text) for text in texts]
        unique = dict(zip(keys, texts))

        self.stats.requests += len(texts)
        self.stats.duplicate_inputs += len(texts) - len(unique)

        found = {}
        missing = {}

        for key, text in unique.items():
            row = self._db.execute(
                "SELECT vector FROM embeddings WHERE namespace=? AND digest=?",
                (self.namespace, key),
            ).fetchone()

            vector = self._decode(row[0]) if row else None

            if vector is None:
                missing[key] = text
            else:
                found[key] = vector
                self.stats.disk_hits += 1

        if missing:
            vectors = np.asarray(
                self.base.embed_texts(list(missing.values())),
                dtype="<f4",
            )

            if vectors.shape != (len(missing), self.dimension):
                raise ValueError("Invalid embedding shape")

            if not np.isfinite(vectors).all() or not np.all(np.any(vectors, axis=1)):
                raise ValueError("Invalid embedding values")

            with self._db:
                self._db.executemany(
                    "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)",
                    (
                        (self.namespace, key, vector.tobytes())
                        for key, vector in zip(missing, vectors)
                    ),
                )

            found.update(zip(missing, vectors))
            self.stats.encoded += len(missing)

        return np.stack([found[key] for key in keys]).astype(np.float32, copy=False)

    def embed_chunks(self, chunks):
        return self.embed_texts([chunk.text for chunk in chunks])

    def embed_text(self, text):
        return self.embed_texts([text])[0]

    def embed_query(self, query):
        return self.base.embed_query(query)

    def cache_stats(self):
        return asdict(self.stats)

    def clear_cache(self):
        with self._db:
            self._db.execute("DELETE FROM embeddings")

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
