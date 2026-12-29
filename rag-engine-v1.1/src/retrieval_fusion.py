"""Weighted reciprocal rank fusion over unique documents, with chunk provenance.

Independent of Qdrant and models. Pass ordered hits (best first).
"""
from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class RankedDocument:
    document_id: str
    score: float
    dense_rank: int | None
    sparse_rank: int | None


def _validate(dense_weight: float, rrf_k: int) -> None:
    if not isfinite(dense_weight) or not 0 <= dense_weight <= 1:
        raise ValueError("dense_weight must be in [0, 1]")
    if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or rrf_k < 1:
        raise ValueError("rrf_k must be a positive integer")


def rank_documents(
    dense_ids: Iterable[str],
    sparse_ids: Iterable[str],
    *,
    dense_weight: float = 0.65,
    rrf_k: int = 10,
) -> list[RankedDocument]:
    """Rank unique document IDs, not individual chunks (ranks start at 1)."""
    _validate(dense_weight, rrf_k)
    dense = dict.fromkeys(dense_ids)
    sparse = dict.fromkeys(sparse_ids)
    dr = {doc: i for i, doc in enumerate(dense, start=1)}
    sr = {doc: i for i, doc in enumerate(sparse, start=1)}

    # For pure dense/sparse preserve exactly that branch's ranking.
    # An empty branch falls back to the available one.
    if not dr and not sr:
        return []
    if not dr:
        dense_weight = 0.0
    elif not sr:
        dense_weight = 1.0

    active = (set(dr) if dense_weight > 0 else set()) | (
        set(sr) if dense_weight < 1 else set()
    )
    out = []
    for doc in active:
        rd, rs = dr.get(doc), sr.get(doc)
        score = (dense_weight / (rrf_k + rd) if rd is not None else 0.0)
        score += ((1.0 - dense_weight) / (rrf_k + rs) if rs is not None else 0.0)
        out.append(RankedDocument(doc, score, rd, rs))

    inf = float("inf")
    return sorted(
        out,
        key=lambda r: (
            -r.score,
            r.dense_rank if r.dense_rank is not None else inf,
            r.sparse_rank if r.sparse_rank is not None else inf,
            r.document_id,
        ),
    )


def document_id(point: Any) -> str:
    """Qdrant scored point or compatible object with payload.document_id key."""
    value = point.payload.get("document_id")
    if value is None:
        raise ValueError("candidate is missing document_id")
    return str(value)


def rank_point_documents(
    dense: Sequence[Any],
    sparse: Sequence[Any],
    *,
    dense_weight: float = 0.65,
    rrf_k: int = 10,
) -> list[RankedDocument]:
    return rank_documents(
        (document_id(p) for p in dense),
        (document_id(p) for p in sparse),
        dense_weight=dense_weight,
        rrf_k=rrf_k,
    )


def select_chunks(
    documents: Sequence[RankedDocument],
    dense: Sequence[Any],
    sparse: Sequence[Any],
    *,
    max_documents: int,
    chunks_per_document: int = 1,
    dense_weight: float = 0.65,
    rrf_k: int = 10,
) -> list[Any]:
    """Represent top documents with their best available chunks.

    Original point objects are returned unchanged; their score remains the
    original branch score, not a document-fusion score. Document order follows
    the supplied fused ranking. Within a document, choose chunks by chunk RRF.
    """
    _validate(dense_weight, rrf_k)
    if max_documents < 1 or chunks_per_document < 1:
        raise ValueError("max_documents and chunks_per_document must be positive")
    if not dense and not sparse:
        return []
    if not dense:
        dense_weight = 0.0
    elif not sparse:
        dense_weight = 1.0

    points: dict[str, Any] = {}
    dr: dict[str, int] = {}
    sr: dict[str, int] = {}
    for branch, ranks in ((dense, dr), (sparse, sr)):
        for p in branch:
            pid = str(p.id)
            if pid not in ranks:
                ranks[pid] = len(ranks) + 1
            if pid in points and document_id(points[pid]) != document_id(p):
                raise ValueError(f"chunk ID collision: {pid}")
            points.setdefault(pid, p)

    active = (set(dr) if dense_weight > 0 else set()) | (
        set(sr) if dense_weight < 1 else set()
    )

    def chunk_key(pid: str):
        d, s = dr.get(pid), sr.get(pid)
        score = (dense_weight / (rrf_k + d) if d is not None else 0.0)
        score += ((1 - dense_weight) / (rrf_k + s) if s is not None else 0.0)
        return (-score, d if d is not None else float("inf"),
                s if s is not None else float("inf"), pid)

    by_doc: dict[str, list[str]] = {}
    for pid in active:
        by_doc.setdefault(document_id(points[pid]), []).append(pid)
    out = []
    seen_docs: set[str] = set()
    for doc in documents:
        if doc.document_id in seen_docs:
            continue
        if len(seen_docs) >= max_documents:
            break
        seen_docs.add(doc.document_id)
        candidates = sorted(by_doc.get(doc.document_id, []), key=chunk_key)
        out.extend(points[pid] for pid in candidates[:chunks_per_document])
    return out
