from enum import StrEnum


class MemoryType(StrEnum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"
    PROSPECTIVE = "prospective"


class MemoryScope(StrEnum):
    USER = "user"
    CHAT = "chat"
    PROJECT = "project"
    AGENT = "agent"
    WORKSPACE = "workspace"


class MemoryStatus(StrEnum):
    ACTIVE = "active"
    PENDING = "pending"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"
    EXPIRED = "expired"
    INVALIDATED = "invalidated"


class MemorySourceType(StrEnum):
    EXPLICIT = "explicit"
    USER_MESSAGE = "user_message"
    IMPORT = "import"
    VERIFIED_EVENT = "verified_event"
    AGENT_RESULT = "agent_result"


class ExtractionMethod(StrEnum):
    MANUAL = "manual"
    RULE_BASED = "rule_based"
    LLM = "llm"
    IMPORT = "import"


class MemoryOperation(StrEnum):
    CREATE = "create"
    REINFORCE = "reinforce"
    UPDATE = "update"
    MERGE = "merge"
    LINK = "link"
    SUPERSEDE = "supersede"
    INVALIDATE = "invalidate"
    ARCHIVE = "archive"
    PENDING = "pending"
    IGNORE = "ignore"
    DELETE = "delete"


class MemoryMode(StrEnum):
    OFF = "off"
    EXPLICIT = "explicit"
    CONSERVATIVE = "conservative"
    AUTOMATIC = "automatic"
    REVIEW = "review"


class Cardinality(StrEnum):
    SINGLE = "single"
    MULTIPLE = "multiple"


class VerificationStatus(StrEnum):
    UNVERIFIED = "unverified"
    CONFIRMED = "confirmed"
    DISPUTED = "disputed"
    REJECTED = "rejected"


class SearchMethod(StrEnum):
    STRUCTURED = "structured"
    LEXICAL = "lexical"
    DENSE = "dense"
    TEMPORAL = "temporal"


class MemoryIntent(StrEnum):
    GENERAL = "general"
    REMEMBER = "remember"
    FORGET = "forget"
    CORRECT = "correct"
    RECALL = "recall"
    INSPECT = "inspect"
    SUPPRESS = "suppress"


class ExtractionMode(StrEnum):
    NONE = "none"
    EXPLICIT = "explicit"
    CONSERVATIVE = "conservative"
    AUTOMATIC = "automatic"
    REVIEW = "review"
