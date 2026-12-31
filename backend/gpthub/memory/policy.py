from dataclasses import dataclass

from .config import MemoryConfig
from .enums import (
    ExtractionMode,
    MemoryIntent,
    MemoryMode,
    MemorySourceType,
)
from .models import (
    MemoryAccessContext,
    MemoryCandidate,
    ScopeRef,
)
from .router import MemoryRoute


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    allow_retrieval: bool = False

    extraction_mode: ExtractionMode = ExtractionMode.NONE

    allow_forget: bool = False
    allow_correction: bool = False
    allow_inspection: bool = False

    suppress_storage: bool = False

    reason: str = ""

    @property
    def allow_extraction(self) -> bool:
        return self.extraction_mode != ExtractionMode.NONE


@dataclass(frozen=True, slots=True)
class CandidateDecision:
    accepted: bool

    requires_review: bool = False

    reason: str = ""


class MemoryPolicy:
    def __init__(
        self,
        config: MemoryConfig | None = None,
    ):
        self.config = config if config is not None else MemoryConfig()

    def evaluate(
        self,
        route: MemoryRoute,
        access: MemoryAccessContext,
        target_scope: ScopeRef,
    ) -> PolicyDecision:

        intent = route.intent

        if intent == MemoryIntent.SUPPRESS:
            return PolicyDecision(
                suppress_storage=True,
                reason="user_requested_suppression",
            )

        if access.is_system_task:
            return PolicyDecision(
                reason="system_task",
            )

        if intent == MemoryIntent.FORGET:
            allowed = (
                target_scope in access.allowed_scopes
                and access.owns_scope(target_scope)
                and target_scope in access.writable_scopes
                and access.is_saved_chat
            )

            return PolicyDecision(
                allow_forget=allowed,
                suppress_storage=True,
                reason=("explicit_forget" if allowed else "forget_not_authorized"),
            )

        if not self.config.enabled:
            return PolicyDecision(
                reason="engine_disabled",
            )

        if not access.memory_enabled:
            return PolicyDecision(
                reason="user_memory_disabled",
            )

        if access.mode == MemoryMode.OFF:
            return PolicyDecision(
                reason="memory_mode_off",
            )

        if not access.is_saved_chat:
            return PolicyDecision(
                suppress_storage=True,
                reason="temporary_chat",
            )

        can_read = access.can_read(target_scope)

        can_write = access.can_write(target_scope)

        if intent == MemoryIntent.INSPECT:
            return PolicyDecision(
                allow_inspection=can_read,
                reason="explicit_inspection",
            )

        if intent == MemoryIntent.RECALL:
            return PolicyDecision(
                allow_retrieval=can_read,
                reason="explicit_recall",
            )

        if intent == MemoryIntent.CORRECT:
            return PolicyDecision(
                allow_retrieval=can_read,
                allow_correction=can_write,
                extraction_mode=(
                    ExtractionMode.EXPLICIT if can_write else ExtractionMode.NONE
                ),
                reason="explicit_correction",
            )

        if intent == MemoryIntent.REMEMBER:
            return PolicyDecision(
                extraction_mode=(
                    ExtractionMode.EXPLICIT if can_write else ExtractionMode.NONE
                ),
                reason="explicit_remember",
            )

        extraction_mode = ExtractionMode.NONE

        if can_write:
            extraction_mode = {
                MemoryMode.EXPLICIT: ExtractionMode.NONE,
                MemoryMode.CONSERVATIVE: ExtractionMode.CONSERVATIVE,
                MemoryMode.AUTOMATIC: ExtractionMode.AUTOMATIC,
                MemoryMode.REVIEW: ExtractionMode.REVIEW,
            }.get(
                access.mode,
                ExtractionMode.NONE,
            )

        return PolicyDecision(
            allow_retrieval=can_read,
            extraction_mode=extraction_mode,
            reason="general_message",
        )

    def evaluate_candidate(
        self,
        candidate: MemoryCandidate,
        access: MemoryAccessContext,
        decision: PolicyDecision,
    ) -> CandidateDecision:

        if not decision.allow_extraction:
            return CandidateDecision(
                accepted=False,
                reason="extraction_not_allowed",
            )

        if decision.suppress_storage:
            return CandidateDecision(
                accepted=False,
                reason="storage_suppressed",
            )

        if not access.can_write(candidate.scope):
            return CandidateDecision(
                accepted=False,
                reason="scope_not_writable",
            )

        if candidate.scope.scope_type != "user":
            # Never publish personal facts or free-form generated text to a shared area.
            if (
                candidate.scope.scope_type != "project"
                or not candidate.key
                or candidate.key.subject != "project"
                or candidate.key.predicate
                not in {"context_window", "embedding_model", "vector_database"}
                or candidate.source.extraction_method != "rule_based"
            ):
                return CandidateDecision(
                    False, reason="shared_scope_requires_project_fact"
                )

        if len(candidate.content) > (self.config.max_content_length):
            return CandidateDecision(
                accepted=False,
                reason="content_too_long",
            )

        source = candidate.source

        if source.actor_id != access.user_id:
            return CandidateDecision(
                accepted=False,
                reason="actor_mismatch",
            )

        if source.chat_id != access.chat_id:
            return CandidateDecision(
                accepted=False,
                reason="chat_mismatch",
            )

        if source.message_id != access.message_id:
            return CandidateDecision(
                accepted=False,
                reason="message_mismatch",
            )

        if not source.evidence:
            return CandidateDecision(
                accepted=False,
                reason="missing_evidence",
            )

        if source.source_type not in (
            MemorySourceType.EXPLICIT,
            MemorySourceType.USER_MESSAGE,
        ):
            return CandidateDecision(
                accepted=False,
                reason="unsupported_source",
            )

        mode = decision.extraction_mode

        if mode == ExtractionMode.EXPLICIT:
            if source.source_type != (MemorySourceType.EXPLICIT):
                return CandidateDecision(
                    accepted=False,
                    reason="explicit_source_required",
                )

            return CandidateDecision(
                accepted=True,
                requires_review=(
                    candidate.confidence < self.config.extraction_min_confidence
                ),
                reason="explicit_candidate",
            )

        confidence = min(
            candidate.confidence,
            source.confidence,
        )

        if confidence < (self.config.extraction_min_confidence):
            return CandidateDecision(
                accepted=False,
                reason="low_confidence",
            )

        if mode == ExtractionMode.CONSERVATIVE:
            if candidate.stability < 0.6:
                return CandidateDecision(
                    accepted=False,
                    reason="low_stability",
                )

        return CandidateDecision(
            accepted=True,
            requires_review=(mode == ExtractionMode.REVIEW),
            reason="candidate_accepted",
        )
