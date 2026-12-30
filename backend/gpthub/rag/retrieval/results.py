"""Ranked retrieval result, independent of neural model loading."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qdrant_client import models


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
