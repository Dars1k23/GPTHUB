"""Связь кандидатов поиска с метками [S1], [S2] в готовом контексте."""

import math
from collections.abc import Mapping


def score_value(value):
    """JSON не допускает NaN и бесконечность."""
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _index(value):
    return value if type(value) is int and value >= 0 else None


def _identifier(value):
    return str(value) if value is not None else None


def _filename(meta):
    name = meta.get("source") or meta.get("filename")
    if not isinstance(name, str):
        return None
    return name.replace("\\", "/").rsplit("/", 1)[-1][:255]


def _sources(built):
    """Один фрагмент может объединять несколько чанков и даже документов."""
    sources = {}
    if built is None:
        return sources
    for number, fragment in enumerate(built.fragments, 1):
        for match in fragment.matches:
            source_id = match.expanded_parent_id or match.chunk_id
            ref = next((r for r in fragment.sources if r.chunk_id == source_id), None)
            sources[match.input_index] = {
                "label": f"S{number}",
                "merged": match.merged,
                "exact_duplicate": match.exact_duplicate,
                "header_document_id": fragment.document_id,
                "source_chunk_id": source_id,
                "expanded_parent_id": match.expanded_parent_id,
                "source_start": ref.start if ref else None,
                "source_end": ref.end if ref else None,
                "source_start_line": ref.start_line if ref else None,
                "source_end_line": ref.end_line if ref else None,
                "fragment_start": ref.fragment_start if ref else None,
                "fragment_end": ref.fragment_end if ref else None,
            }
    return sources


def chunk_rows(result, *, all_candidates, filenames):
    """Копируем только разрешённые поля, не удерживаем payload при генерации."""
    built = result.context_result
    sources = _sources(built)
    dropped = dict(built.exclusions) if built is not None else {}
    # original_rank отсылает к поиску, input_index — к списку после реранкера.
    ranked = {r.original_rank: (i, r) for i, r in enumerate(result.reranked, 1)}
    for position, point in enumerate(result.candidates, 1):
        i, item = ranked.get(position, (None, None))
        source = sources.get(i)
        if not source and not all_candidates:
            continue
        payload = point.payload if isinstance(point.payload, Mapping) else {}
        meta = payload.get("metadata")
        if not isinstance(meta, Mapping):
            meta = {}
        row = {
            "document_id": _identifier(payload.get("document_id")),
            "chunk_id": _identifier(point.id),
            "chunk_index": _index(payload.get("index")),
            "parent_id": _identifier(meta.get("parent_id")),
            "original_rank": position,
            "rank": item.rank if item else None,
            "retrieval_score": score_value(point.score),
            "reranker_score": score_value(item.reranker_score)
            if item and result.reranker_applied else None,
            "start": _index(meta.get("start")), "end": _index(meta.get("end")),
            "start_line": _index(meta.get("start_line")),
            "end_line": _index(meta.get("end_line")),
            "status": "included" if source else dropped.get(i, "not_selected"),
            "label": None,
        }
        if source:
            row.update(source)
        if filenames:
            row["filename"] = _filename(meta)
        yield row
