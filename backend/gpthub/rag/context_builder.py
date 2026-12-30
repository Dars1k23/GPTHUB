"""Build source-grounded RAG context from ranked chunks.

No model downloads or database dependencies. Offsets refer to Python string
positions in Document.content (the extracted text, not the original file bytes).
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gpthub.rag.retrieval.results import RerankedResult


@dataclass(frozen=True)
class ContextConfig:
    max_context_tokens: int = 4096
    merge_overlaps: bool = True
    merge_adjacent: bool = False
    expand_parents: bool = True
    max_parent_tokens: int = 1024
    # Near-duplicate removal is opt-in. Never apply it to code/tables.
    near_duplicate_threshold: float | None = None
    shingle_size: int = 4
    min_shingles: int = 20

    def __post_init__(self):
        if self.max_context_tokens < 0:
            raise ValueError("max_context_tokens must be >= 0")
        if self.max_parent_tokens <= 0:
            raise ValueError("max_parent_tokens must be > 0")
        if self.shingle_size <= 0 or self.min_shingles <= 0:
            raise ValueError("shingle_size and min_shingles must be > 0")
        t = self.near_duplicate_threshold
        if t is not None and not 0 < t <= 1:
            raise ValueError("near_duplicate_threshold must be in (0, 1]")


@dataclass(frozen=True)
class SourceReference:
    chunk_id: str
    document_id: str
    filename: str
    file_type: str
    start: int | None
    end: int | None
    start_line: int | None
    end_line: int | None
    # Half-open positions in the resulting fragment, not in the file.
    fragment_start: int
    fragment_end: int


@dataclass(frozen=True)
class ContextMatch:
    """Scores of the original retrieved child, not of its expanded parent."""
    chunk_id: str
    rank: int
    original_rank: int
    retrieval_score: float
    reranker_score: float
    input_index: int
    expanded_parent_id: str | None = None
    merged: bool = False
    exact_duplicate: bool = False


@dataclass(frozen=True)
class ContextFragment:
    text: str
    document_id: str
    filename: str
    file_type: str
    start: int | None
    end: int | None
    sources: tuple[SourceReference, ...]
    matches: tuple[ContextMatch, ...]

    @property
    def best_match(self) -> ContextMatch:
        return min(self.matches, key=lambda m: (m.rank, m.input_index))

    @property
    def rank(self) -> int:
        return self.best_match.rank

    @property
    def reranker_score(self) -> float:
        return self.best_match.reranker_score

    @property
    def retrieval_score(self) -> float:
        return self.best_match.retrieval_score


@dataclass(frozen=True)
class ContextResult:
    text: str
    fragments: tuple[ContextFragment, ...]
    references: dict[str, tuple[SourceReference, ...]]
    token_count: int
    token_budget: int
    input_count: int
    invalid_count: int
    budget_skipped: int
    near_duplicate_skipped: int
    overlap_merges: int
    exact_duplicates_removed: int
    # Позиция во входном списке с единицы и причина исключения.
    exclusions: tuple[tuple[int, str], ...] = ()

    @property
    def included_candidates(self) -> int:
        return sum(len(f.matches) for f in self.fragments)

    @property
    def expanded_parents(self) -> int:
        return len({
            m.expanded_parent_id
            for f in self.fragments for m in f.matches
            if m.expanded_parent_id is not None
        })


def _position(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _line(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _chunk_data(obj: Any) -> tuple[str, str, str, Mapping] | None:
    """Accept our Chunk or a Qdrant Record/ScoredPoint with payload."""
    if obj is None:
        return None
    payload = getattr(obj, "payload", None)
    if isinstance(payload, Mapping):
        doc_id = payload.get("document_id")
        text = payload.get("text")
        metadata = payload.get("metadata")
    else:
        doc_id = getattr(obj, "document_id", None)
        text = getattr(obj, "text", None)
        metadata = getattr(obj, "metadata", None)

    chunk_id = getattr(obj, "id", None)
    if (
        chunk_id is None or not str(chunk_id)
        or doc_id is None or not str(doc_id)
        or not isinstance(text, str) or not text.strip()
    ):
        return None

    if not isinstance(metadata, Mapping):
        metadata = {}
    return str(chunk_id), str(doc_id), text, metadata


def _fragment(data: tuple[str, str, str, Mapping],
              match: ContextMatch) -> ContextFragment:
    chunk_id, doc_id, text, meta = data
    start, end = _position(meta.get("start")), _position(meta.get("end"))
    # Invalid or absent coordinates are not trusted for merging.
    if start is None or end is None or end - start != len(text):
        start = end = None
    filename = str(meta.get("source") or meta.get("filename") or "unknown")
    kind = str(meta.get("file_type") or filename.rsplit(".", 1)[-1]).lower().lstrip(".")
    ref = SourceReference(
        chunk_id=chunk_id, document_id=doc_id,
        filename=filename, file_type=kind, start=start, end=end,
        start_line=_line(meta.get("start_line")),
        end_line=_line(meta.get("end_line")),
        fragment_start=0, fragment_end=len(text),
    )
    return ContextFragment(text, doc_id, filename, kind, start, end,
                           (ref,), (match,))


def _priority(fragment: ContextFragment) -> tuple[int, int]:
    m = fragment.best_match
    return m.rank, m.input_index


def _unique(items: Iterable) -> tuple:
    # Preserve order as well as equality; references are frozen dataclasses.
    return tuple(dict.fromkeys(items))


def _shift_sources(fragment: ContextFragment, shift: int) -> tuple[SourceReference, ...]:
    return tuple(replace(r, fragment_start=r.fragment_start + shift,
                         fragment_end=r.fragment_end + shift)
                 for r in fragment.sources)


def _merge(a: ContextFragment, b: ContextFragment,
           merge_adjacent: bool) -> ContextFragment | None:
    if a.document_id != b.document_id:
        return None
    if a.start is None or a.end is None or b.start is None or b.end is None:
        return None
    if b.start < a.start:
        a, b = b, a
    # Do not fill gaps with invented text.
    if b.start > a.end or (b.start == a.end and not merge_adjacent):
        return None

    overlap_end = min(a.end, b.end)
    overlap_len = max(0, overlap_end - b.start)
    if a.text[b.start - a.start:overlap_end - a.start] != b.text[:overlap_len]:
        return None
    text = a.text if b.end <= a.end else a.text + b.text[overlap_len:]
    base = min((a, b), key=_priority)
    refs = _unique((*_shift_sources(a, 0), *_shift_sources(b, b.start - a.start)))
    return replace(base, text=text, start=a.start, end=max(a.end, b.end),
                   sources=refs, matches=_unique(
                       replace(m, merged=True) for m in (*a.matches, *b.matches)
                   ))


# Restrict approximate deduplication to ordinary prose files and use exact case
# and punctuation. This is still a heuristic, not semantic equivalence.
PROSE_TYPES = frozenset({"txt", "pdf", "docx", "rst"})
_SHINGLE_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _shingles(text: str, size: int) -> set[tuple[str, ...]]:
    tokens = _SHINGLE_TOKEN.findall(text)
    return {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def shingle_jaccard(a: str, b: str, size: int = 4) -> float:
    """Set Jaccard over contiguous, case-sensitive word/punctuation shingles."""
    if size <= 0:
        raise ValueError("size must be > 0")
    left, right = _shingles(a, size), _shingles(b, size)
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _near_duplicate(a: ContextFragment, b: ContextFragment,
                    config: ContextConfig) -> bool:
    if config.near_duplicate_threshold is None:
        return False
    if a.file_type not in PROSE_TYPES or b.file_type not in PROSE_TYPES:
        return False
    # Avoid conflating changed numerical values and formulas where possible.
    if re.findall(r"\d+", a.text) != re.findall(r"\d+", b.text):
        return False
    left = _shingles(a.text, config.shingle_size)
    right = _shingles(b.text, config.shingle_size)
    if min(len(left), len(right)) < config.min_shingles:
        return False
    return len(left & right) / len(left | right) >= config.near_duplicate_threshold


class ContextBuilder:
    def __init__(
        self,
        tokenizer: Any = None,
        config: ContextConfig | None = None,
        *,
        token_counter: Callable[[str], int] | None = None,
        parent_lookup: Callable[[str], Any] | None = None,
    ):
        if (tokenizer is None) == (token_counter is None):
            raise ValueError("Provide exactly one of tokenizer or token_counter")

        self.config = config or ContextConfig()
        self.tokenizer = tokenizer
        self.token_counter = token_counter
        self.parent_lookup = parent_lookup

    def count_tokens(self, text: str) -> int:
        if self.token_counter is None:
            count = len(self.tokenizer.encode(
                text, add_special_tokens=False, truncation=False,
            ))
        else:
            count = self.token_counter(text)
        if type(count) is not int or count < 0:
            raise ValueError("Token counter must return a non-negative int")
        return count

    def _expand(
        self, child: ContextFragment, parent_id: Any, cache: dict[str, Any],
    ) -> ContextFragment | None:
        if (not self.config.expand_parents or self.parent_lookup is None
                or not isinstance(parent_id, str) or not parent_id):
            return None
        if parent_id not in cache:
            cache[parent_id] = self.parent_lookup(parent_id)
        data = _chunk_data(cache[parent_id])
        if data is None or data[0] != parent_id:
            return None
        if data[3].get("level") not in (None, "parent"):
            return None

        parent = _fragment(data, replace(child.best_match, expanded_parent_id=parent_id))
        if (parent.document_id != child.document_id or parent.start is None
                or parent.end is None or child.start is None or child.end is None
                or not parent.start <= child.start <= child.end <= parent.end):
            return None
        offset = child.start - parent.start
        if parent.text[offset:offset + len(child.text)] != child.text:
            return None
        if len(parent.text) == len(child.text):
            return None
        if self.count_tokens(parent.text) > self.config.max_parent_tokens:
            return None
        return parent

    def _compose(
        self, raw: list[ContextFragment],
    ) -> tuple[list[ContextFragment], int, int]:
        # Merge spans before cross-document exact dedup, so alternative
        # locations remain available for merging.
        merged: list[ContextFragment] = []
        merges = 0
        for fragment in sorted(raw, key=_priority):
            current = fragment
            if self.config.merge_overlaps or self.config.merge_adjacent:
                i = 0
                while i < len(merged):
                    other = merged[i]
                    if not self.config.merge_overlaps:
                        adjacent = (
                            current.end is not None and other.start is not None
                            and current.end == other.start
                        ) or (
                            other.end is not None and current.start is not None
                            and other.end == current.start
                        )
                        if not adjacent:
                            i += 1
                            continue
                    combined = _merge(other, current, self.config.merge_adjacent)
                    if combined is None:
                        i += 1
                        continue
                    current = combined
                    merged.pop(i)
                    merges += 1
                    # A bridge chunk can now join another prior span.
                    i = 0
            merged.append(current)

        # Python's string hash table also checks equality (no hash-only matches).
        unique: list[ContextFragment] = []
        by_text: dict[str, int] = {}
        duplicates = 0
        for fragment in sorted(merged, key=_priority):
            idx = by_text.get(fragment.text)
            if idx is not None:
                old = unique[idx]
                unique[idx] = replace(
                    old, sources=_unique((*old.sources, *fragment.sources)),
                    # Сохраняем происхождение копии, её заголовок не выводится.
                    matches=old.matches + tuple(
                        replace(m, exact_duplicate=True) for m in fragment.matches
                    ),
                )
                duplicates += 1
                continue
            by_text[fragment.text] = len(unique)
            unique.append(fragment)

        # Approximate duplicates do NOT become equivalent source references.
        result: list[ContextFragment] = []
        for fragment in unique:
            if any(_near_duplicate(fragment, prev, self.config) for prev in result):
                continue
            result.append(fragment)
        return result, merges, duplicates

    @staticmethod
    def _render(fragments: Iterable[ContextFragment]) -> str:
        blocks = []
        for i, f in enumerate(fragments, 1):
            # JSON quoting keeps newlines in filenames out of source headers.
            filename = json.dumps(f.filename, ensure_ascii=False)
            location = "" if f.start is None else f" | chars {f.start}:{f.end}"
            blocks.append(f"[S{i}] {filename}{location}\n{f.text}")
        return "\n\n".join(blocks)

    def build(self, candidates: Iterable[RerankedResult]) -> ContextResult:
        """Greedily select ranked fragments within the exact rendered budget.

        The caller reserves tokens for the prompt, chat history and output
        separately. Select children first; expand parents with spare budget.
        No partial chunks are created: if a child does not fit, try the next.
        """
        raw: list[ContextFragment] = []
        valid: list[tuple[ContextFragment, Any]] = []
        invalid = 0
        input_count = 0
        for input_count, result in enumerate(candidates, 1):
            data = _chunk_data(getattr(result, "point", None))
            if data is None:
                invalid += 1
                continue
            try:
                match = ContextMatch(
                    data[0], int(result.rank), int(result.original_rank),
                    float(result.retrieval_score), float(result.reranker_score),
                    input_count,
                )
                if (match.rank <= 0 or match.original_rank <= 0
                        or not math.isfinite(match.retrieval_score)
                        or not math.isfinite(match.reranker_score)):
                    raise ValueError("Invalid candidate scores or ranks")
            except (AttributeError, TypeError, ValueError, OverflowError):
                invalid += 1
                continue
            valid.append((_fragment(data, match), data[3].get("parent_id")))

        budget = self.config.max_context_tokens
        if self.count_tokens("") > budget:
            raise ValueError("Token counter exceeds budget even for empty context")

        selected: list[ContextFragment] = []
        rendered = ""
        token_count = self.count_tokens(rendered)
        merge_count = duplicate_count = 0
        over_budget: set[int] = set()
        cache: dict[str, Any] = {}

        parent_ids = {
            child.best_match.input_index: parent_id
            for child, parent_id in valid
        }

        def match_ids(fragments: Iterable[ContextFragment]) -> set[int]:
            return {m.input_index for f in fragments for m in f.matches}

        # Pass 1: retain as many high-ranked child matches as possible.
        for child, _ in sorted(valid, key=lambda pair: _priority(pair[0])):
            trial, merges, duplicates = self._compose([*raw, child])
            if child.best_match.input_index not in match_ids(trial):
                continue
            text = self._render(trial)
            count = self.count_tokens(text)
            if count > budget:
                over_budget.add(child.best_match.input_index)
                continue
            raw.append(child)
            selected, rendered, token_count = trial, text, count
            merge_count, duplicate_count = merges, duplicates

        # Pass 2: expand only already-selected matches. Never sacrifice
        # a selected match for added context, even with approximate dedup.
        if self.config.expand_parents and self.parent_lookup is not None:
            for i, child in enumerate(raw):
                before = match_ids(selected)
                key = child.best_match.input_index
                if key not in before:
                    continue
                parent = self._expand(child, parent_ids[key], cache)
                if parent is None:
                    continue
                trial_raw = [*raw]
                trial_raw[i] = parent
                trial, merges, duplicates = self._compose(trial_raw)
                if not before.issubset(match_ids(trial)):
                    continue
                text = self._render(trial)
                count = self.count_tokens(text)
                if count > budget:
                    continue
                raw = trial_raw
                selected, rendered, token_count = trial, text, count
                merge_count, duplicate_count = merges, duplicates

        # После склейки похожий фрагмент может исчезнуть при повторном отборе.
        # Определяем причины по финальному набору, сохраняя исходные позиции.
        included = match_ids(selected)
        exclusions = []
        for i in range(1, input_count + 1):
            if i in included:
                continue
            if i not in parent_ids:
                reason = "invalid"
            elif i in over_budget:
                reason = "budget"
            else:
                reason = "near_duplicate"
            exclusions.append((i, reason))

        return ContextResult(
            text=rendered, fragments=tuple(selected),
            references={f"S{i}": f.sources for i, f in enumerate(selected, 1)},
            token_count=token_count, token_budget=budget, input_count=input_count,
            invalid_count=invalid, budget_skipped=len(over_budget),
            near_duplicate_skipped=len(exclusions) - invalid - len(over_budget),
            exclusions=tuple(exclusions),
            overlap_merges=merge_count, exact_duplicates_removed=duplicate_count,
        )
