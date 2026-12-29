from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch

from qdrant_client import models
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer, AutoModelForCausalLM


DEFAULT_CROSS_ENCODER = "BAAI/bge-reranker-v2-m3"
DEFAULT_QWEN = "Qwen/Qwen3-Reranker-0.6B"

DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)


@dataclass(frozen=True)
class RerankerConfig:
    batch_size: int = 4
    max_length: int = 1024
    device: str | None = None

    def __post_init__(self):

        if self.batch_size <= 0:
            raise ValueError("Некорректный batch_size")

        if self.max_length < 128:
            raise ValueError("Некорректный max_length")


@dataclass(frozen=True)
class RerankedResult:
    point: models.ScoredPoint

    retrieval_score: float
    reranker_score: float

    original_rank: int
    rank: int

    @property
    def text(self) -> str:
        return str((self.point.payload or {}).get("text", ""))

    @property
    def rank_change(self) -> int:
        return self.original_rank - self.rank


class BaseReranker(ABC):
    def __init__(
        self,
        model_name: str,
        config: RerankerConfig | None = None,
    ):

        self.model_name = model_name
        self.config = config or RerankerConfig()

        self.device = self.config.device or self.select_device()

    @staticmethod
    def select_device() -> str:

        if torch.cuda.is_available():
            return "cuda"

        if torch.backends.mps.is_available():
            return "mps"

        return "cpu"

    @abstractmethod
    def score(
        self,
        query: str,
        documents: list[str],
    ) -> np.ndarray:

        raise NotImplementedError

    def rerank(
        self,
        query: str,
        candidates: list[models.ScoredPoint],
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[RerankedResult]:

        if not query.strip():
            raise ValueError("Пустой запрос")

        if top_k <= 0:
            raise ValueError("Некорректный top_k")

        if not candidates:
            return []

        if score_threshold is not None:
            if not np.isfinite(score_threshold):
                raise ValueError("Некорректный threshold")

        documents = []
        valid_candidates = []

        for original_rank, point in enumerate(candidates, start=1):
            text = (point.payload or {}).get("text")

            if not isinstance(text, str):
                continue

            if not text.strip():
                continue

            documents.append(text)

            valid_candidates.append((original_rank, point))

        if not documents:
            return []

        scores = np.asarray(
            self.score(query, documents),
            dtype=np.float32,
        )

        if scores.shape != (len(documents),):
            raise ValueError(f"Некорректная форма scores: {scores.shape}")

        if not np.all(np.isfinite(scores)):
            raise ValueError("Scores содержат NaN или Inf")

        # Stable сохраняет исходный порядок
        # при одинаковых оценках.
        indices = np.argsort(
            -scores,
            kind="stable",
        )

        results = []

        for index in indices:
            i = int(index)
            score = float(scores[i])

            if score_threshold is not None and score < score_threshold:
                continue

            original_rank, point = valid_candidates[i]

            results.append(
                RerankedResult(
                    point=point,
                    retrieval_score=float(point.score),
                    reranker_score=score,
                    original_rank=original_rank,
                    rank=len(results) + 1,
                )
            )

            if len(results) >= top_k:
                break

        return results


class CrossEncoderReranker(BaseReranker):
    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER,
        config: RerankerConfig | None = None,
    ):

        super().__init__(model_name, config)

        self.model = CrossEncoder(
            self.model_name,
            device=self.device,
            max_length=self.config.max_length,
        )

        if self.model.config.num_labels != 1:
            raise ValueError("Ожидается модель с одним выходным логитом")

    def score(
        self,
        query: str,
        documents: list[str],
    ) -> np.ndarray:

        if not query.strip():
            raise ValueError("Пустой запрос")

        if not documents:
            return np.empty(0, dtype=np.float32)

        pairs = [(query, document) for document in documents]

        scores = self.model.predict(
            pairs,
            batch_size=self.config.batch_size,
            activation_fn=torch.nn.Sigmoid(),
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return np.asarray(
            scores,
            dtype=np.float32,
        ).reshape(-1)


class QwenReranker(BaseReranker):
    PREFIX = (
        "<|im_start|>system\n"
        "Judge whether the Document meets the requirements "
        "based on the Query and the Instruct provided. "
        "Note that the answer can only be "
        '"yes" or "no".'
        "<|im_end|>\n"
        "<|im_start|>user\n"
    )

    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self,
        model_name: str = DEFAULT_QWEN,
        config: RerankerConfig | None = None,
        instruction: str = DEFAULT_INSTRUCTION,
    ):

        super().__init__(model_name, config)

        self.instruction = instruction

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            padding_side="left",
        )

        dtype = (
            torch.float16 if self.device.startswith(("cuda", "mps")) else torch.float32
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.yes_id = self.get_token_id("yes")
        self.no_id = self.get_token_id("no")

        self.prefix_ids = self.tokenizer.encode(
            self.PREFIX,
            add_special_tokens=False,
        )

        self.suffix_ids = self.tokenizer.encode(
            self.SUFFIX,
            add_special_tokens=False,
        )

        self.content_budget = (
            self.config.max_length - len(self.prefix_ids) - len(self.suffix_ids)
        )

        if self.content_budget <= 0:
            raise ValueError("Недостаточный бюджет токенов")

    def get_token_id(self, text: str) -> int:

        ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        if len(ids) != 1:
            raise ValueError(f"{text!r} не является одним токеном")

        return ids[0]

    def format_input(
        self,
        query: str,
        document: str,
    ) -> str:

        return (
            f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {document}"
        )

    def prepare_batch(
        self,
        query: str,
        documents: list[str],
    ):

        inputs = [self.format_input(query, document) for document in documents]

        encoded = self.tokenizer(
            inputs,
            padding=False,
            truncation=True,
            max_length=self.content_budget,
            add_special_tokens=False,
            return_attention_mask=False,
        )

        input_ids = [
            self.prefix_ids + ids + self.suffix_ids for ids in encoded["input_ids"]
        ]

        batch = self.tokenizer.pad(
            {"input_ids": input_ids},
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        return batch.to(self.device)

    @torch.inference_mode()
    def score(
        self,
        query: str,
        documents: list[str],
    ) -> np.ndarray:

        if not query.strip():
            raise ValueError("Пустой запрос")

        if not documents:
            return np.empty(0, dtype=np.float32)

        results = []

        batch_size = self.config.batch_size

        for start in range(0, len(documents), batch_size):
            batch_documents = documents[start : start + batch_size]

            batch = self.prepare_batch(
                query,
                batch_documents,
            )

            outputs = self.model(
                **batch,
                use_cache=False,
                logits_to_keep=1,
            )

            logits = outputs.logits[:, -1, :].float()

            yes_logits = logits[:, self.yes_id]
            no_logits = logits[:, self.no_id]

            scores = torch.sigmoid(yes_logits - no_logits)

            results.append(scores.cpu().numpy())

        return np.concatenate(results).astype(np.float32)
