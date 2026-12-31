from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID, uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_validator,
)

from .enums import (
    Cardinality,
    ExtractionMethod,
    MemoryMode,
    MemoryOperation,
    MemoryScope,
    MemorySourceType,
    MemoryStatus,
    MemoryType,
    SearchMethod,
    VerificationStatus,
)

Score = Annotated[float, Field(ge=0.0, le=1.0)]

NonEmptyStr = Annotated[
    str,
    Field(min_length=1),
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class MemoryModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )


class ScopeRef(MemoryModel):
    scope_type: MemoryScope
    scope_id: NonEmptyStr


class MemoryKey(MemoryModel):
    subject: NonEmptyStr
    predicate: NonEmptyStr

    cardinality: Cardinality = Cardinality.SINGLE

    qualifier: str | None = None


class MemorySource(MemoryModel):
    id: UUID = Field(default_factory=uuid4)

    source_type: MemorySourceType
    extraction_method: ExtractionMethod

    actor_id: str | None = None
    chat_id: str | None = None
    message_id: str | None = None

    evidence: str | None = None
    source_digest: str | None = None

    extractor_version: str | None = None

    observed_at: AwareDatetime = Field(default_factory=utc_now)

    confidence: Score = 1.0

    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class MemoryCandidate(MemoryModel):
    id: UUID = Field(default_factory=uuid4)

    scope: ScopeRef

    memory_type: MemoryType
    category: NonEmptyStr

    content: NonEmptyStr

    key: MemoryKey | None = None
    value: JsonValue = None

    source: MemorySource

    importance: Score = 0.5
    confidence: Score = 0.5
    stability: Score = 0.5

    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED

    valid_from: AwareDatetime | None = None
    valid_to: AwareDatetime | None = None
    expires_at: AwareDatetime | None = None

    pinned: bool = False

    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_candidate(self):
        if self.memory_type == MemoryType.SEMANTIC:
            if self.key is None:
                raise ValueError("Semantic memory requires a memory key")

        if self.valid_from and self.valid_to:
            if self.valid_to <= self.valid_from:
                raise ValueError("valid_to must be later than valid_from")

        if self.valid_from and self.expires_at:
            if self.expires_at <= self.valid_from:
                raise ValueError("expires_at must be later than valid_from")

        return self


class MemoryRecord(MemoryModel):
    id: UUID = Field(default_factory=uuid4)
    logical_id: UUID = Field(default_factory=uuid4)

    owner_id: NonEmptyStr
    scope: ScopeRef

    memory_type: MemoryType
    category: NonEmptyStr

    content: NonEmptyStr

    key: MemoryKey | None = None
    value: JsonValue = None

    normalized_value: str | None = None
    content_hash: NonEmptyStr

    importance: Score = 0.5
    confidence: Score = 0.5
    stability: Score = 0.5

    pinned: bool = False

    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED

    status: MemoryStatus = MemoryStatus.ACTIVE

    version: int = Field(default=1, ge=1)
    supersedes_id: UUID | None = None

    created_at: AwareDatetime = Field(default_factory=utc_now)

    updated_at: AwareDatetime = Field(default_factory=utc_now)

    valid_from: AwareDatetime = Field(default_factory=utc_now)

    valid_to: AwareDatetime | None = None
    expires_at: AwareDatetime | None = None

    last_confirmed_at: AwareDatetime | None = None
    last_accessed_at: AwareDatetime | None = None

    access_count: int = Field(default=0, ge=0)

    source_ids: list[UUID] = Field(default_factory=list)

    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_record(self):
        if self.memory_type == MemoryType.SEMANTIC:
            if self.key is None:
                raise ValueError("Semantic memory requires a memory key")

        if self.version == 1 and self.supersedes_id:
            raise ValueError("First version cannot supersede another record")

        if self.version > 1 and not self.supersedes_id:
            raise ValueError("Updated memory requires supersedes_id")

        if self.supersedes_id == self.id:
            raise ValueError("Memory cannot supersede itself")

        if self.valid_to and self.valid_to <= self.valid_from:
            raise ValueError("Invalid validity interval")

        if self.expires_at and self.expires_at <= self.valid_from:
            raise ValueError("Invalid expiration time")

        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot precede created_at")

        return self

    def is_valid_at(
        self,
        at: datetime | None = None,
    ) -> bool:
        at = at or utc_now()

        if at.tzinfo is None or at.utcoffset() is None:
            raise ValueError("Timestamp must be timezone-aware")

        if self.valid_from > at:
            return False

        if self.valid_to and at >= self.valid_to:
            return False

        if self.expires_at and at >= self.expires_at:
            return False

        return True

    def overlaps(self, start: datetime | None, end: datetime | None) -> bool:
        """The record has an exclusive upper bound. Query endpoints are inclusive."""
        return (end is None or self.valid_from <= end) and (
            start is None
            or all(
                boundary is None or start < boundary
                for boundary in (self.valid_to, self.expires_at)
            )
        )

    def is_active(
        self,
        at: datetime | None = None,
    ) -> bool:
        return (
            self.status == MemoryStatus.ACTIVE
            and self.verification_status
            not in (
                VerificationStatus.REJECTED,
                VerificationStatus.DISPUTED,
            )
            and self.is_valid_at(at)
        )


class MemoryAccessContext(MemoryModel):
    user_id: NonEmptyStr

    chat_id: str | None = None
    message_id: str | None = None

    message_revision: int = Field(default=0, ge=0)

    allowed_scopes: list[ScopeRef] = Field(default_factory=list)

    writable_scopes: list[ScopeRef] = Field(default_factory=list)

    mode: MemoryMode = MemoryMode.EXPLICIT

    memory_enabled: bool = True
    is_saved_chat: bool = True
    is_system_task: bool = False

    def owns_scope(self, scope: ScopeRef) -> bool:
        if scope.scope_type == MemoryScope.USER:
            return scope.scope_id == self.user_id
        if scope.scope_type == MemoryScope.CHAT:
            return scope.scope_id == self.chat_id
        return True  # Membership of shared scopes is checked by the trusted caller.

    def can_read(self, scope: ScopeRef) -> bool:
        if not self.owns_scope(scope) or not self.is_saved_chat:
            return False

        if not self.memory_enabled:
            return False

        if self.mode == MemoryMode.OFF:
            return False

        if self.is_system_task:
            return False

        return scope in self.allowed_scopes

    def can_write(self, scope: ScopeRef) -> bool:
        if not self.can_read(scope):
            return False

        if not self.is_saved_chat:
            return False

        return scope in self.writable_scopes


class MemoryQuery(MemoryModel):
    text: str = ""

    memory_types: list[MemoryType] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    scopes: list[ScopeRef] = Field(default_factory=list)

    subject: str | None = None
    predicate: str | None = None

    as_of: AwareDatetime | None = None
    time_from: AwareDatetime | None = None
    time_to: AwareDatetime | None = None

    include_historical: bool = False

    top_k: int = Field(default=10, ge=1, le=100)
    min_relevance: Score = 0.3

    @model_validator(mode="after")
    def validate_query(self):
        if self.time_from and self.time_to:
            if self.time_from > self.time_to:
                raise ValueError("Invalid query time interval")

        return self

    @model_validator(mode="after")
    def validate_search_criteria(self):
        has_criteria = any(
            (
                self.text.strip(),
                self.subject,
                self.predicate,
                self.categories,
                self.memory_types,
                self.as_of is not None,
                self.time_from is not None,
                self.time_to is not None,
            )
        )

        if not has_criteria:
            raise ValueError("MemoryQuery requires at least one search criterion")

        return self


class MemoryHit(MemoryModel):
    record: MemoryRecord

    relevance: Score
    importance: Score
    freshness: Score

    confidence: Score

    dense_score: float | None = None
    lexical_score: float | None = None
    structured_score: float | None = None
    temporal_score: float | None = None

    fusion_score: float | None = None

    methods: list[SearchMethod] = Field(default_factory=list)

    @property
    def utility(self) -> float:
        return 0.5 * self.relevance + 0.3 * self.importance + 0.2 * self.freshness


class MemoryDiagnostics(MemoryModel):
    structured_candidates: int = Field(default=0, ge=0)
    lexical_candidates: int = Field(default=0, ge=0)
    dense_candidates: int = Field(default=0, ge=0)
    temporal_candidates: int = Field(default=0, ge=0)

    fused_candidates: int = Field(default=0, ge=0)
    filtered_candidates: int = Field(default=0, ge=0)
    returned_candidates: int = Field(default=0, ge=0)

    elapsed_ms: float = Field(default=0.0, ge=0)

    degraded: bool = False

    warnings: list[str] = Field(default_factory=list)


class MemoryResult(MemoryModel):
    query: MemoryQuery

    hits: list[MemoryHit] = Field(default_factory=list)

    diagnostics: MemoryDiagnostics = Field(default_factory=MemoryDiagnostics)


class ConsolidationDecision(MemoryModel):
    operation: MemoryOperation

    candidate_id: UUID

    target_id: UUID | None = None

    related_ids: list[UUID] = Field(default_factory=list)

    confidence: Score = 0.5

    reason: NonEmptyStr


class MemoryWriteResult(MemoryModel):
    candidate_id: UUID

    operation: MemoryOperation

    success: bool

    record_id: UUID | None = None
    logical_id: UUID | None = None

    reason: str | None = None

    warnings: list[str] = Field(default_factory=list)


class MemoryBatchWriteResult(MemoryModel):
    results: list[MemoryWriteResult] = Field(default_factory=list)

    @property
    def successful(self) -> int:
        return sum(result.success for result in self.results)

    @property
    def failed(self) -> int:
        return len(self.results) - self.successful

    @property
    def all_succeeded(self) -> bool:
        return bool(self.results) and self.failed == 0
