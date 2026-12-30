from __future__ import annotations

from typing import TYPE_CHECKING
import torch
import numpy as np
from threading import Condition

from sentence_transformers import SentenceTransformer

if TYPE_CHECKING:
    from gpthub.rag.models import Chunk


DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"

DEFAULT_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


class EmbeddingModel:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        batch_size: int = 16,
        query_prompt_name: str | None = "auto",
        revision: str | None = None,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size должен быть больше нуля")

        self.model_name = model_name
        self.device = device or self.select_device()
        self.batch_size = batch_size
        self._turn = Condition()
        self._busy = False
        self._queries = 0

        self.revision = (
            revision
            if revision is not None
            else DEFAULT_REVISION
            if model_name == DEFAULT_MODEL
            else None
        )

        self.model = SentenceTransformer(
            model_name,
            device=self.device,
            revision=self.revision,
            model_kwargs={"dtype": torch.float32} if self.device == "cpu" else None,
        )

        dimension = self.model.get_embedding_dimension()

        if dimension is None or dimension <= 0:
            raise ValueError("Не удалось определить размерность модели")

        self.dimension: int = dimension

        if query_prompt_name == "auto":
            self.query_prompt_name = "query" if "query" in self.model.prompts else None
        else:
            self.query_prompt_name = query_prompt_name

        if (
            self.query_prompt_name is not None
            and self.query_prompt_name not in self.model.prompts
        ):
            raise ValueError(f"Неизвестный промпт: {self.query_prompt_name}")

    @staticmethod
    def select_device() -> str:
        """Автоматически выбирает устройство."""

        if torch.cuda.is_available():
            return "cuda"

        if torch.backends.mps.is_available():
            return "mps"

        return "cpu"

    @staticmethod
    def normalize(vectors: np.ndarray) -> np.ndarray:
        """Выполняет L2-нормализацию в FP32."""

        vectors = np.asarray(vectors, dtype=np.float32)

        norms = np.linalg.norm(
            vectors,
            axis=-1,
            keepdims=True,
        )

        if not np.all(np.isfinite(norms)):
            raise ValueError("Эмбеддинги содержат NaN или Inf")

        if np.any(norms == 0):
            raise ValueError("Обнаружен нулевой эмбеддинг")

        return vectors / norms

    def embed_texts(
        self,
        texts: list[str],
    ) -> np.ndarray:
        """Векторизует список текстов."""

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        batches = [
            self._encode(texts[start:start + self.batch_size], prompt="", interactive=False)
            for start in range(0, len(texts), self.batch_size)
        ]
        return self.normalize(np.concatenate(batches))

    def embed_text(
        self,
        text: str,
    ) -> np.ndarray:
        """Векторизует отдельный текст."""

        return self.embed_texts([text])[0]

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:
        """Векторизует поисковый запрос."""

        if not query.strip():
            raise ValueError("Пустой поисковый запрос")

        prompt = (
            self.model.prompts[self.query_prompt_name]
            if self.query_prompt_name is not None
            else ""
        )

        return self.normalize(self._encode(query, prompt=prompt, interactive=True))

    def _encode(self, inputs, *, prompt, interactive):
        # A document releases the shared model after each batch, so a waiting
        # query gets the next turn. SentenceTransformer itself isn't reentrant.
        with self._turn:
            if interactive:
                self._queries += 1
            try:
                self._turn.wait_for(lambda: not self._busy and (interactive or not self._queries))
                self._busy = True
            finally:
                if interactive:
                    self._queries -= 1
        try:
            vectors = self.model.encode(
                inputs, batch_size=self.batch_size, prompt=prompt,
                normalize_embeddings=False, convert_to_numpy=True, show_progress_bar=False,
            )
            return np.asarray(vectors, dtype=np.float32)
        finally:
            with self._turn:
                self._busy = False
                self._turn.notify_all()

    def embed_chunks(
        self,
        chunks: list[Chunk],
    ) -> np.ndarray:
        """Векторизует список чанков."""

        texts = [chunk.text for chunk in chunks]

        return self.embed_texts(texts)
