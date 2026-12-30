from __future__ import annotations

import ast
import json
import re
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import uuid4

from gpthub.rag.models import Chunk, Document


CHUNKING_VERSION = "2.0.0"
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n\s*\n")
LINE_END = re.compile(r"\r\n|\n|\r")
WORD_END = re.compile(r"\s+")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
TEX_HEADING = re.compile(
    r"\\(part|chapter|section|subsection|subsubsection)\*?\{([^{}]+)\}"
)
TEX_DISPLAY = re.compile(
    r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]"
    r"|\\begin\{(equation\*?|align\*?|gather\*?|multline\*?)\}"
    r"[\s\S]*?\\end\{\1\}"
)
CODE_TYPES = {
    "py",
    "pyi",
    "js",
    "ts",
    "jsx",
    "tsx",
    "c",
    "cpp",
    "h",
    "hpp",
    "java",
    "go",
    "rs",
    "swift",
    "kt",
    "cs",
    "sh",
    "sql",
    "r",
}
TABLE_TYPES = {"csv", "tsv", "xlsx"}
STRUCTURED_TYPES = CODE_TYPES | TABLE_TYPES | {"md", "markdown", "json", "jsonl", "tex"}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    metadata: dict = field(default_factory=dict)


@dataclass
class HierarchicalChunks:
    parents: list[Chunk]
    children: list[Chunk]


class Budget:
    """Characters by default; otherwise count actual model input tokens."""

    def __init__(self, size: int, overlap: int, tokenizer: Any = None):
        if not isinstance(size, int) or not isinstance(overlap, int):
            raise TypeError("chunk_size and overlap must be integers")
        if not 0 <= overlap < size:
            raise ValueError("Require 0 <= overlap < chunk_size")
        self.size = size
        self.overlap = overlap
        self.tokenizer = tokenizer
        self.unit = "tokens" if tokenizer is not None else "characters"

    def count(self, text: str, *, overlap: bool = False) -> int:
        if self.tokenizer is None:
            return len(text)
        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=not overlap,
                truncation=False,
            )
        )

    def fits(self, text: str) -> bool:
        return self.count(text) <= self.size

    def fit_end(self, text: str, start: int, end: int) -> int:
        """Find a fitting nonempty prefix; no assumption of exact token additivity."""
        if self.tokenizer is None:
            return min(start + self.size, end)

        # Exponential probing avoids encoding the entire remaining document.
        if not self.fits(text[start : start + 1]):
            raise ValueError("Token budget too small for one character")
        good = start + 1
        while good < end:
            probe = min(end, start + 2 * (good - start))
            if not self.fits(text[start:probe]):
                break
            good = probe
        if good == end:
            return good

        # BPE length is not strictly monotonic. We need a valid fitting
        # prefix, not necessarily the mathematically longest prefix.
        lo, hi = good + 1, probe - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.fits(text[start:mid]):
                good = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return good


def _file_type(document: Document) -> str:
    return document.file_type.lower().lstrip(".")


def _line_offsets(text: str) -> list[int]:
    return [0, *(m.end() for m in LINE_END.finditer(text))]


def create_chunk(
    document: Document,
    start: int,
    end: int,
    index: int,
    strategy: str,
    *,
    metadata: dict | None = None,
    budget: Budget | None = None,
    line_offsets: list[int] | None = None,
) -> Chunk:
    text = document.content[start:end]
    data = {
        **(metadata or {}),
        "source": document.filename,
        "file_type": document.file_type,
        "start": start,
        "end": end,
        "strategy": strategy,
        "chunking_version": CHUNKING_VERSION,
        "char_count": len(text),
    }
    if budget is not None:
        data["size_unit"] = budget.unit
        data["size"] = budget.count(text)
    if line_offsets is not None:
        data["start_line"] = bisect_right(line_offsets, start)
        data["end_line"] = bisect_right(line_offsets, end - 1)
    return Chunk(
        id=str(uuid4()),
        document_id=document.id,
        text=text,
        index=index,
        metadata=data,
    )


def validate_parameters(chunk_size: int, overlap: int) -> None:
    Budget(chunk_size, overlap)


# ---------------------------------------------------------
# Fixed-size baseline: deliberately permits cutting words.
# ---------------------------------------------------------


def fixed_size_chunking(
    document: Document,
    chunk_size: int = 1000,
    overlap: int = 200,
    *,
    tokenizer: Any = None,
) -> list[Chunk]:
    budget = Budget(chunk_size, overlap, tokenizer)
    text = document.content
    chunks = []
    start = previous_end = 0
    lines = _line_offsets(text)

    while start < len(text):
        end = budget.fit_end(text, start, len(text))
        if end <= previous_end:
            # With BPE, the overlap may consume the entire next window.
            start = previous_end
            end = budget.fit_end(text, start, len(text))
        chunks.append(
            create_chunk(
                document,
                start,
                end,
                len(chunks),
                "fixed_size",
                budget=budget,
                line_offsets=lines,
            )
        )
        if end == len(text):
            break
        previous_end = end
        if tokenizer is None or overlap == 0:
            start = end - overlap
        else:
            # Find a suffix within the overlap budget (no special tokens).
            low, high, best = start + 1, end, end
            while low <= high:
                mid = (low + high) // 2
                if budget.count(text[mid:end], overlap=True) <= overlap:
                    best, high = mid, mid - 1
                else:
                    low = mid + 1
            start = best
    return chunks


# ---------------------------------------------------------
# Recursive splitting and shared whole-unit overlap.
# ---------------------------------------------------------


def _partition(start: int, end: int, cuts: list[int]) -> list[Span]:
    points = [start, *sorted({p for p in cuts if start < p < end}), end]
    return [Span(a, b) for a, b in zip(points, points[1:]) if a < b]


def _split_at(text: str, span: Span, pattern: re.Pattern) -> list[Span]:
    return _partition(
        span.start,
        span.end,
        [span.start + m.end() for m in pattern.finditer(text[span.start : span.end])],
    )


def _refine(
    text: str,
    span: Span,
    budget: Budget,
    patterns: tuple[re.Pattern, ...] = (LINE_END, WORD_END),
) -> list[Span]:
    """Recursively split only oversized units, retaining all source characters."""
    if budget.fits(text[span.start : span.end]):
        return [span]
    if patterns:
        parts = _split_at(text, span, patterns[0])
        return [
            piece
            for part in parts
            for piece in _refine(text, part, budget, patterns[1:])
        ]
    result = []
    start = span.start
    while start < span.end:
        end = budget.fit_end(text, start, span.end)
        result.append(Span(start, end))
        start = end
    return result


def recursive_split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Legacy string API: lossless recursive splitting with no overlap."""
    budget = Budget(chunk_size, 0)
    if not text:
        return []
    patterns = tuple(re.compile(re.escape(s)) for s in separators if s)
    units = _refine(text, Span(0, len(text)), budget, patterns)
    return [text[s.start : s.end] for s in _pack(text, units, budget)]


def _text_units(text: str, span: Span) -> list[Span]:
    return _split_at(text, span, SENTENCE_END)


def _pack(text: str, units: list[Span], budget: Budget) -> list[Span]:
    """Greedy packing; carry whole previous units only if there is new content."""
    result = []
    i = 0
    while i < len(units):
        j = i + 1
        start = units[i].start
        while j < len(units) and budget.fits(text[start : units[j].end]):
            j += 1
        end = units[j - 1].end
        if not budget.fits(text[start:end]):
            raise ValueError("Internal error: unit exceeds chunk budget")
        result.append(Span(start, end))
        if j == len(units):
            break
        next_i = j
        if budget.overlap:
            # Do not repeat an entire previous chunk. Ensure the next
            # chunk can accommodate at least one previously unseen unit.
            while next_i - 1 > i:
                candidate = units[next_i - 1].start
                if budget.count(text[candidate:end], overlap=True) > budget.overlap:
                    break
                if not budget.fits(text[candidate : units[j].end]):
                    break
                next_i -= 1
        i = next_i
    return result


def _markdown_units(text: str, span: Span) -> list[Span]:
    """Keep fenced code blocks as units, unless the budget forces subdivision."""
    units = []
    pos = span.start
    prose_start = pos
    opening = None
    fence_start = pos
    for line in text[span.start : span.end].splitlines(keepends=True):
        match = FENCE.match(line.rstrip("\r\n"))
        if match:
            mark, rest = match.groups()
            if opening is None:
                if prose_start < pos:
                    units.extend(_text_units(text, Span(prose_start, pos)))
                opening = mark
                fence_start = pos
            elif (
                mark[0] == opening[0] and len(mark) >= len(opening) and not rest.strip()
            ):
                opening = None
                units.append(Span(fence_start, pos + len(line)))
                prose_start = pos + len(line)
        pos += len(line)
    if opening is not None:
        units.append(Span(fence_start, span.end))
    elif prose_start < span.end:
        units.extend(_text_units(text, Span(prose_start, span.end)))
    return units


def _tex_units(text: str, span: Span) -> list[Span]:
    units = []
    pos = span.start
    for match in TEX_DISPLAY.finditer(text[span.start : span.end]):
        a, b = span.start + match.start(), span.start + match.end()
        if pos < a:
            units.extend(_text_units(text, Span(pos, a)))
        units.append(Span(a, b))
        pos = b
    if pos < span.end:
        units.extend(_text_units(text, Span(pos, span.end)))
    return units


def _units_for(text: str, span: Span, kind: str) -> list[Span]:
    if kind in CODE_TYPES | TABLE_TYPES | {"jsonl"}:
        return _split_at(text, span, LINE_END)
    if kind in {"md", "markdown"}:
        return _markdown_units(text, span)
    if kind == "tex":
        return _tex_units(text, span)
    if kind == "json":
        return [span]
    return _text_units(text, span)


def _chunk_sections(
    document: Document,
    sections: list[Span],
    budget: Budget,
    strategy: str,
    *,
    kind: str = "",
) -> list[Chunk]:
    text = document.content
    lines = _line_offsets(text)
    chunks = []
    for section in sections:
        if section.start >= section.end:
            continue
        if budget.fits(text[section.start : section.end]):
            packed = [section]
        else:
            units = [
                piece
                for unit in _units_for(text, section, kind)
                for piece in _refine(text, unit, budget)
            ]
            packed = _pack(text, units, budget)
        for span in packed:
            chunks.append(
                create_chunk(
                    document,
                    span.start,
                    span.end,
                    len(chunks),
                    strategy,
                    metadata=section.metadata,
                    budget=budget,
                    line_offsets=lines,
                )
            )
    return chunks


def recursive_chunking(
    document: Document,
    chunk_size: int = 1000,
    overlap: int = 200,
    *,
    tokenizer: Any = None,
) -> list[Chunk]:
    budget = Budget(chunk_size, overlap, tokenizer)
    return _chunk_sections(
        document,
        [Span(0, len(document.content))],
        budget,
        "recursive",
    )


# ---------------------------------------------------------
# Structure-aware section detectors.
# ---------------------------------------------------------


def _python_sections(text: str, budget: Budget) -> list[Span]:
    tree = ast.parse(text)
    offsets = _line_offsets(text)
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    def start_of(node: Any) -> int:
        line = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        return offsets[line - 1]

    nodes = [node for node in tree.body if isinstance(node, defs)]
    points = [(start_of(node), node) for node in nodes]
    if not points:
        return [Span(0, len(text), {"language": "python"})]
    sections = []
    if points[0][0] > 0:
        sections.append(
            Span(0, points[0][0], {"language": "python", "scope": "module"})
        )
    for i, (start, node) in enumerate(points):
        end = points[i + 1][0] if i + 1 < len(points) else len(text)
        metadata = {
            "language": "python",
            "symbol": node.name,
            "scope": "class" if isinstance(node, ast.ClassDef) else "function",
        }
        if isinstance(node, ast.ClassDef) and not budget.fits(text[start:end]):
            methods = [n for n in node.body if isinstance(n, defs)]
            if methods:
                method_points = [(start_of(n), n) for n in methods]
                if method_points[0][0] > start:
                    sections.append(Span(start, method_points[0][0], metadata))
                for j, (a, method) in enumerate(method_points):
                    b = method_points[j + 1][0] if j + 1 < len(method_points) else end
                    sections.append(
                        Span(
                            a,
                            b,
                            {
                                **metadata,
                                "class": node.name,
                                "symbol": f"{node.name}.{method.name}",
                                "scope": "class"
                                if isinstance(method, ast.ClassDef)
                                else "method",
                            },
                        )
                    )
                continue
        sections.append(Span(start, end, metadata))
    return sections


def _markdown_sections(text: str) -> list[Span]:
    points: list[tuple[int, dict]] = [(0, {})]
    heading_path: list[tuple[int, str]] = []
    opening = None
    pos = 0
    for line in text.splitlines(keepends=True):
        clean = line.rstrip("\r\n")
        fence = FENCE.match(clean)
        if fence:
            mark, rest = fence.groups()
            if opening is None:
                opening = mark
            elif (
                mark[0] == opening[0] and len(mark) >= len(opening) and not rest.strip()
            ):
                opening = None
        elif opening is None:
            match = HEADING.match(clean)
            if match:
                level = len(match[1])
                title = re.sub(r"[ \t]+#+$", "", match[2]).strip()
                heading_path = [(n, v) for n, v in heading_path if n < level]
                heading_path.append((level, title))
                points.append(
                    (
                        pos,
                        {
                            "section": title,
                            "heading_path": [v for _, v in heading_path],
                        },
                    )
                )
        pos += len(line)
    return _spans_from_points(text, points)


def _spans_from_points(text: str, points: list[tuple[int, dict]]) -> list[Span]:
    # Deduplicate position zero; later metadata wins.
    ordered = sorted(dict(points).items())
    return [
        Span(a, ordered[i + 1][0] if i + 1 < len(ordered) else len(text), meta)
        for i, (a, meta) in enumerate(ordered)
        if a < len(text)
    ]


def _xlsx_sections(text: str) -> list[Span]:
    # Matches the existing loader's flattened "Sheet: NAME" convention.
    points = [(0, {})]
    for m in re.finditer(r"(?m)^Sheet: ([^\r\n]+)", text):
        tail = text[m.end() :].lstrip("\r\n")
        first_row = tail.splitlines()[0] if tail else ""
        if first_row.startswith("Sheet: "):
            first_row = ""
        points.append((m.start(), {"sheet": m[1], "sheet_first_row": first_row}))
    return _spans_from_points(text, points)


def _tex_sections(text: str) -> list[Span]:
    points = [(0, {})]
    levels = {
        "part": 0,
        "chapter": 1,
        "section": 2,
        "subsection": 3,
        "subsubsection": 4,
    }
    path = []
    for m in TEX_HEADING.finditer(text):
        level = levels[m[1]]
        path = [(n, v) for n, v in path if n < level]
        path.append((level, m[2]))
        points.append(
            (m.start(), {"section": m[2], "heading_path": [v for _, v in path]})
        )
    return _spans_from_points(text, points)


def _json_sections(text: str) -> list[Span]:
    """Lossless top-level array items or object fields; no JSON reserialization."""
    decoder = json.JSONDecoder()
    # Full validation before using partial boundaries.
    json.loads(text)
    pos = len(text) - len(text.lstrip())
    if pos == len(text) or text[pos] not in "[{":
        return [Span(0, len(text))]
    is_object = text[pos] == "{"
    pos += 1
    cuts = []
    while True:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] in "]}":
            break
        if is_object:
            _, pos = decoder.raw_decode(text, pos)
            while text[pos].isspace():
                pos += 1
            pos += 1  # colon
            while text[pos].isspace():
                pos += 1
        _, pos = decoder.raw_decode(text, pos)
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if text[pos] == ",":
            pos += 1
            cuts.append(pos)
        else:
            break
    return _partition(0, len(text), cuts)


def structural_chunking(
    document: Document,
    chunk_size: int = 1000,
    overlap: int = 200,
    *,
    tokenizer: Any = None,
) -> list[Chunk]:
    budget = Budget(chunk_size, overlap, tokenizer)
    text = document.content
    kind = _file_type(document)
    if kind not in STRUCTURED_TYPES:
        return recursive_chunking(document, chunk_size, overlap, tokenizer=tokenizer)
    if not text:
        return []
    try:
        if kind in {"py", "pyi"}:
            sections = _python_sections(text, budget)
        elif kind in {"md", "markdown"}:
            sections = _markdown_sections(text)
        elif kind == "xlsx":
            sections = _xlsx_sections(text)
        elif kind == "tex":
            sections = _tex_sections(text)
        elif kind == "json":
            # Pack adjacent top-level elements rather than creating a
            # separate vector for every tiny JSON field.
            sections = _json_sections(text)
            units = [
                part for section in sections for part in _refine(text, section, budget)
            ]
            lines = _line_offsets(text)
            return [
                create_chunk(
                    document,
                    span.start,
                    span.end,
                    i,
                    "structural",
                    budget=budget,
                    line_offsets=lines,
                )
                for i, span in enumerate(_pack(text, units, budget))
            ]
        else:
            sections = [Span(0, len(text))]
    except (SyntaxError, ValueError, RecursionError):
        # Invalid Python/JSON: still preserve content and line boundaries.
        sections = [Span(0, len(text), {"fallback": "invalid_syntax"})]
        kind = ""
        return _chunk_sections(document, sections, budget, "recursive", kind=kind)
    return _chunk_sections(document, sections, budget, "structural", kind=kind)


# ---------------------------------------------------------
# Optional semantic splitting. The embedding model is reused.
# ---------------------------------------------------------


def semantic_chunking(
    document: Document,
    chunk_size: int = 1000,
    overlap: int = 200,
    *,
    tokenizer: Any = None,
    embedder: Any = None,
    threshold: float | None = None,
    min_fraction: float = 0.25,
) -> list[Chunk]:
    budget = Budget(chunk_size, overlap, tokenizer)
    kind = _file_type(document)
    if kind in CODE_TYPES | TABLE_TYPES | {"json", "jsonl"}:
        return structural_chunking(document, chunk_size, overlap, tokenizer=tokenizer)
    if embedder is None:
        raise ValueError("semantic strategy requires embedder=EmbeddingModel()")
    if threshold is not None and not -1 <= threshold <= 1:
        raise ValueError("threshold must be in [-1, 1]")
    if not 0 <= min_fraction <= 1:
        raise ValueError("min_fraction must be in [0, 1]")
    text = document.content
    if not text:
        return []
    if budget.fits(text):
        return _chunk_sections(document, [Span(0, len(text))], budget, "semantic")
    if kind in {"md", "markdown"}:
        sections = _markdown_sections(text)
    elif kind == "tex":
        sections = _tex_sections(text)
    else:
        sections = [Span(0, len(text))]

    import numpy as np

    groups = []
    for section in sections:
        units = [
            piece
            for unit in _units_for(text, section, kind)
            for piece in _refine(text, unit, budget)
        ]
        if len(units) < 2:
            groups.append(section)
            continue
        # Embed bounded batches to avoid keeping all intermediate activations.
        similarities = []
        previous = None
        for i in range(0, len(units), 128):
            batch = units[i : i + 128]
            vectors = np.asarray(
                embedder.embed_texts([text[u.start : u.end] for u in batch]),
                dtype=np.float32,
            )
            if vectors.ndim != 2 or vectors.shape[0] != len(batch):
                raise ValueError("Invalid embeddings shape")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.all(np.isfinite(norms)) or np.any(norms == 0):
                raise ValueError("Invalid embeddings")
            vectors = vectors / norms
            if previous is not None:
                similarities.append(float(np.clip(previous @ vectors[0], -1, 1)))
            similarities.extend(
                np.clip(np.sum(vectors[:-1] * vectors[1:], axis=1), -1, 1).tolist()
            )
            previous = vectors[-1]

        # Adaptive low-similarity boundary, with a margin against a uniform corpus.
        cut = (
            threshold
            if threshold is not None
            else min(
                float(np.quantile(similarities, 0.2)),
                float(np.median(similarities)) - 0.10,
            )
        )
        start = section.start
        group_size = 0
        for i, similarity in enumerate(similarities):
            unit = units[i]
            end = unit.end
            # Additive size estimate is used only for the minimum; _pack
            # still enforces the exact maximum on the actual substring.
            group_size += budget.count(text[unit.start : end], overlap=True)
            if similarity < cut and group_size >= budget.size * min_fraction:
                groups.append(
                    Span(start, end, {**section.metadata, "semantic_threshold": cut})
                )
                start = end
                group_size = 0
        if start < section.end:
            groups.append(
                Span(
                    start, section.end, {**section.metadata, "semantic_threshold": cut}
                )
            )

    # Semantic boundaries are hard; overlap is limited to the interior of a group.
    return _chunk_sections(document, groups, budget, "semantic", kind=kind)


# ---------------------------------------------------------
# Routing and two-level parent/child retrieval.
# ---------------------------------------------------------

CHUNKERS = {
    "fixed_size": fixed_size_chunking,
    "recursive": recursive_chunking,
    "structural": structural_chunking,
    "semantic": semantic_chunking,
}


def chunk_document(
    document: Document,
    chunk_size: int = 1000,
    overlap: int = 200,
    strategy: str = "auto",
    *,
    tokenizer: Any = None,
    embedder: Any = None,
    semantic_threshold: float | None = None,
) -> list[Chunk]:
    """Backwards compatible. Auto is deterministic and never calls an LLM."""
    if strategy == "auto":
        strategy = (
            "structural" if _file_type(document) in STRUCTURED_TYPES else "recursive"
        )
    if strategy not in CHUNKERS:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    if strategy == "semantic":
        return semantic_chunking(
            document,
            chunk_size,
            overlap,
            tokenizer=tokenizer,
            embedder=embedder,
            threshold=semantic_threshold,
        )
    return CHUNKERS[strategy](document, chunk_size, overlap, tokenizer=tokenizer)


def hierarchical_chunking(
    document: Document,
    parent_size: int = 2400,
    child_size: int = 1000,
    overlap: int = 200,
    *,
    tokenizer: Any = None,
    strategy: str = "auto",
) -> HierarchicalChunks:
    """Parents do not overlap; index children and store parents separately."""
    if parent_size < child_size:
        raise ValueError("parent_size must be >= child_size")
    child_budget = Budget(child_size, overlap, tokenizer)
    if strategy == "semantic":
        raise ValueError("Use auto, structural, recursive or fixed_size for hierarchy")
    parents = chunk_document(document, parent_size, 0, strategy, tokenizer=tokenizer)
    children = []
    lines = _line_offsets(document.content)
    for parent in parents:
        parent.metadata["level"] = "parent"
        parent.metadata["parent_id"] = None
        # Preserve its original scope; do not reparse potentially incomplete code.
        base = parent.metadata["start"]
        end = parent.metadata["end"]
        section = Span(
            base,
            end,
            {
                k: v
                for k, v in parent.metadata.items()
                if k
                not in {
                    "start",
                    "end",
                    "start_line",
                    "end_line",
                    "size",
                    "size_unit",
                    "char_count",
                    "level",
                    "parent_id",
                }
            },
        )
        kind = _file_type(document)
        if child_budget.fits(parent.text):
            spans = [section]
        elif strategy == "fixed_size":
            local = replace(document, content=parent.text)
            spans = [
                Span(base + c.metadata["start"], base + c.metadata["end"])
                for c in fixed_size_chunking(
                    local, child_size, overlap, tokenizer=tokenizer
                )
            ]
        else:
            units = [
                piece
                for unit in _units_for(document.content, section, kind)
                for piece in _refine(document.content, unit, child_budget)
            ]
            spans = _pack(document.content, units, child_budget)
        for span in spans:
            children.append(
                create_chunk(
                    document,
                    span.start,
                    span.end,
                    len(children),
                    "hierarchical",
                    metadata={
                        **section.metadata,
                        "level": "child",
                        "parent_id": parent.id,
                        "parent_start": base,
                        "parent_end": end,
                    },
                    budget=child_budget,
                    line_offsets=lines,
                )
            )
    return HierarchicalChunks(parents, children)
