from dataclasses import dataclass, field


@dataclass
class Document:
    id: str
    filename: str
    file_type: str
    content: str
    content_hash: str
    encoding: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    id: str
    document_id: str
    text: str
    index: int
    metadata: dict = field(default_factory=dict)
