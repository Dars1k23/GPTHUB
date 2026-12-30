"""Context-aware dense representations without changing source chunks."""
from dataclasses import dataclass
from pathlib import PurePosixPath
import unicodedata

from gpthub.rag.models import Chunk


@dataclass(frozen=True)
class RepresentationConfig:
    mode: str = "section"
    max_prefix_tokens: int = 64
    heading_depth: int = 2

    def __post_init__(self):
        if self.mode not in {"raw", "title", "section"}:
            raise ValueError("Unknown representation mode")
        if self.max_prefix_tokens < 0 or self.heading_depth < 1:
            raise ValueError("Invalid representation budget")


def _label(value):
    if not isinstance(value, str):
        return ""
    return " ".join(unicodedata.normalize("NFC", value).split())


def _title(metadata):
    name = _label(metadata.get("source")) or _label(metadata.get("path"))
    name = PurePosixPath(name.replace("\\", "/")).name
    path = PurePosixPath(name)
    if path.suffix.lower() in {".md", ".markdown", ".txt", ".pdf", ".docx", ".csv", ".xlsx", ".tex"}:
        return path.stem
    return name


def _labels(chunk, config):
    title = _title(chunk.metadata)
    labels = [title] if title else []
    if config.mode == "section":
        meta = chunk.metadata
        headings = meta.get("heading_path")
        if not isinstance(headings, (list, tuple)):
            headings = []
        headings = [_label(x) for x in headings]
        headings = [x for x in headings if x and x.casefold() != title.casefold()]
        if not headings:
            headings = [_label(meta.get("section"))]
        labels.extend(headings[-config.heading_depth:])
        labels.extend(_label(meta.get(k)) for k in ("symbol", "sheet"))
    seen = set()
    result = []
    for label in labels:
        key = label.casefold()
        if label and key not in seen:
            seen.add(key)
            result.append(label)
    return result


def build_retrieval_text(
    chunk: Chunk, tokenizer, config: RepresentationConfig | None = None,
    *, max_sequence_length: int | None = None,
) -> str:
    """Prepend source labels only to the dense encoder input.

    Original chunk text, metadata and source positions are never altered.
    Keep the complete body and drop context labels if they do not fit.
    """
    config = config or RepresentationConfig()
    if config.mode == "raw" or not chunk.text or config.max_prefix_tokens == 0:
        return chunk.text

    def count(s, special=False):
        return len(tokenizer.encode(s, add_special_tokens=special, truncation=False))

    def fits(prefix):
        return (count(prefix) <= config.max_prefix_tokens
                and (max_sequence_length is None
                     or count(prefix + chunk.text, special=True) <= max_sequence_length))

    # Prefer the document title and then add specific section information.
    accepted = []
    for label in _labels(chunk, config):
        candidate = " > ".join([*accepted, label]) + "\n\n"
        if fits(candidate):
            accepted.append(label)
    if not accepted:
        return chunk.text
    return " > ".join(accepted) + "\n\n" + chunk.text


class ContextualEmbeddingModel:
    """Drop-in adapter for the existing RAGEngine. Shares the loaded model."""

    def __init__(self, base, config: RepresentationConfig | None = None, *, tokenizer=None):
        self.base = base
        self.config = config or RepresentationConfig()
        self.tokenizer = tokenizer if tokenizer is not None else self.model.tokenizer

    def __getattr__(self, name):
        return getattr(self.base, name)

    def embed_chunks(self, chunks: list[Chunk]):
        if self.config.mode == "raw":
            return self.base.embed_chunks(chunks)
        limit = getattr(self.model, "max_seq_length", None)
        if not isinstance(limit, int) or limit <= 0:
            limit = None
        texts = [
            build_retrieval_text(
                chunk, self.tokenizer, self.config,
                max_sequence_length=limit,
            )
            for chunk in chunks
        ]
        return self.base.embed_texts(texts)

    def embed_query(self, query: str):
        # Preserve the model's original query prompt and normalization.
        return self.base.embed_query(query)
