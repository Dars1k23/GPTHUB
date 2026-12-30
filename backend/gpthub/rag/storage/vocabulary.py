import sqlite3

from pathlib import Path
from threading import RLock
from collections.abc import Iterable

from gpthub.rag.retrieval.tokenizer import TOKENIZER_VERSION


VOCABULARY_VERSION = "1.0.0"

MAX_TOKEN_ID = 2**32 - 1


class Vocabulary:
    def __init__(
        self,
        path: str | Path | None = None,
        tokenizer_signature: str = TOKENIZER_VERSION,
    ):

        self.path = Path(path) if path is not None else None

        self.tokenizer_signature = tokenizer_signature

        self._lock = RLock()
        self._closed = False

        self._token_to_id: dict[str, int] = {}
        self._id_to_token: list[str] = []

        if self.path is not None:
            self.path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        database = str(self.path) if self.path is not None else ":memory:"

        self._connection = sqlite3.connect(
            database,
            check_same_thread=False,
            timeout=30.0,
        )

        try:
            self._connection.execute("PRAGMA journal_mode=WAL")

            self._connection.execute("PRAGMA synchronous=FULL")

            self._initialize_database()
            self._load_vocabulary()

        except Exception:
            self._connection.close()
            self._closed = True
            raise

    def _ensure_open(self) -> None:

        if self._closed:
            raise RuntimeError("Vocabulary уже закрыт")

    def _initialize_database(self) -> None:

        with self._connection:
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS vocabulary (
                    id INTEGER PRIMARY KEY,
                    token TEXT NOT NULL UNIQUE,

                    CHECK (
                        id >= 0
                        AND id <= 4294967295
                    )
                )
            """)

            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)

            metadata = {
                "vocabulary_version": VOCABULARY_VERSION,
                "tokenizer_signature": self.tokenizer_signature,
            }

            for key, value in metadata.items():
                self._connection.execute(
                    """
                    INSERT OR IGNORE INTO metadata
                    (key, value)
                    VALUES (?, ?)
                """,
                    (key, value),
                )

                row = self._connection.execute(
                    """
                    SELECT value
                    FROM metadata
                    WHERE key = ?
                """,
                    (key,),
                ).fetchone()

                if row is None or row[0] != value:
                    raise ValueError(f"Несовместимый словарь: {key}")

    def _load_vocabulary(self) -> None:

        rows = self._connection.execute("""
            SELECT id, token
            FROM vocabulary
            ORDER BY id
        """).fetchall()

        token_to_id: dict[str, int] = {}
        id_to_token: list[str] = []

        for token_id, token in rows:
            if token_id != len(id_to_token):
                raise ValueError("Нарушена последовательность ID")

            token_to_id[token] = token_id
            id_to_token.append(token)

        self._token_to_id = token_to_id
        self._id_to_token = id_to_token

    @staticmethod
    def _validate_token(token: str) -> None:

        if not isinstance(token, str):
            raise TypeError("Токен должен быть строкой")

        if not token or not token.strip():
            raise ValueError("Пустой токен")

    def __len__(self) -> int:

        with self._lock:
            self._ensure_open()
            return len(self._id_to_token)

    @property
    def size(self) -> int:
        return len(self)

    def __contains__(self, token: str) -> bool:

        with self._lock:
            self._ensure_open()
            return token in self._token_to_id

    def get_id(self, token: str) -> int | None:

        with self._lock:
            self._ensure_open()
            return self._token_to_id.get(token)

    def get_token(self, token_id: int) -> str | None:

        with self._lock:
            self._ensure_open()

            if 0 <= token_id < len(self._id_to_token):
                return self._id_to_token[token_id]

            return None

    def add(self, token: str) -> int:

        return self.add_many([token])[token]

    def add_many(
        self,
        tokens: Iterable[str],
    ) -> dict[str, int]:

        unique_tokens: dict[str, None] = {}

        for token in tokens:
            self._validate_token(token)
            unique_tokens[token] = None

        with self._lock:
            self._ensure_open()

            new_tokens = [
                token for token in unique_tokens if token not in self._token_to_id
            ]

            if new_tokens:
                start_id = len(self._id_to_token)

                last_id = start_id + len(new_tokens) - 1

                if last_id > MAX_TOKEN_ID:
                    raise OverflowError("Исчерпан диапазон ID")

                rows = [
                    (start_id + offset, token)
                    for offset, token in enumerate(new_tokens)
                ]

                # Сначала записываем в SQLite.
                # Кеш обновляем только после commit.

                with self._connection:
                    self._connection.executemany(
                        """
                        INSERT INTO vocabulary
                        (id, token)
                        VALUES (?, ?)
                    """,
                        rows,
                    )

                for token_id, token in rows:
                    self._token_to_id[token] = token_id
                    self._id_to_token.append(token)

            return {token: self._token_to_id[token] for token in unique_tokens}

    def encode(
        self,
        tokens: Iterable[str],
        add_new: bool = False,
    ) -> list[int]:

        tokens = list(tokens)

        with self._lock:
            self._ensure_open()

            if add_new:
                self.add_many(tokens)

            return [
                self._token_to_id[token]
                for token in tokens
                if token in self._token_to_id
            ]

    def decode(
        self,
        token_ids: Iterable[int],
    ) -> list[str]:

        result: list[str] = []

        with self._lock:
            self._ensure_open()

            for token_id in token_ids:
                if not 0 <= token_id < len(self._id_to_token):
                    raise KeyError(f"Неизвестный ID: {token_id}")

                result.append(self._id_to_token[token_id])

        return result

    def encode_frequencies(
        self,
        frequencies: dict[str, float],
        add_new: bool = False,
    ) -> dict[int, float]:

        with self._lock:
            self._ensure_open()

            if add_new:
                self.add_many(frequencies.keys())

            return {
                self._token_to_id[token]: weight
                for token, weight in frequencies.items()
                if token in self._token_to_id
            }

    def stats(self) -> dict:

        with self._lock:
            self._ensure_open()

            size = len(self._id_to_token)

            return {
                "size": size,
                "max_id": size - 1 if size else None,
                "persistent": self.path is not None,
                "path": (str(self.path) if self.path is not None else None),
                "vocabulary_version": VOCABULARY_VERSION,
                "tokenizer_signature": self.tokenizer_signature,
            }

    def snapshot(self) -> dict[str, int]:

        with self._lock:
            self._ensure_open()

            return self._token_to_id.copy()

    def close(self) -> None:

        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True

    def __enter__(self):

        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()
