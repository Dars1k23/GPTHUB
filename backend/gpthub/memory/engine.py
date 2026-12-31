import hashlib
import json
from collections.abc import Sequence
from time import perf_counter
from uuid import UUID, uuid4

from .config import MemoryConfig
from .consolidation import MemoryConsolidator
from .enums import (
    MemoryIntent,
    MemoryOperation,
    MemoryStatus,
)
from .extraction import (
    ExtractionRequest,
    HybridExtractor,
)
from .lifecycle import (
    ForgetResult,
    ForgettingEngine,
    MaintenanceResult,
    MemoryMaintenance,
)
from .models import (
    MemoryAccessContext,
    MemoryQuery,
    MemoryRecord,
    MemoryResult,
    MemoryWriteResult,
    ScopeRef,
    utc_now,
)
from .planner import MemoryQueryPlanner, WorkingMemory
from .policy import MemoryPolicy
from .ranking import MemoryRanker
from .results import (
    InspectionResult,
    ObservationResult,
)
from .retrieval import HybridRetriever
from .router import MemoryRoute, MemoryRouter
from .storage.protocols import MemoryRepository


class MemoryEngine:
    def __init__(
        self,
        *,
        repository: MemoryRepository,
        router: MemoryRouter,
        policy: MemoryPolicy,
        extractor: HybridExtractor,
        consolidator: MemoryConsolidator,
        retriever: HybridRetriever,
        ranker: MemoryRanker,
        forgetting: ForgettingEngine,
        maintenance: MemoryMaintenance,
        config: MemoryConfig | None = None,
    ):

        self.config = config or MemoryConfig()

        self.repository = repository

        self.router = router
        self.policy = policy

        self.extractor = extractor
        self.consolidator = consolidator

        self.retriever = retriever
        self.planner = MemoryQueryPlanner(retriever.structured, self.config)
        self.working = WorkingMemory(self.config)
        self.ranker = ranker

        self.forgetting = forgetting
        self.maintenance = maintenance

    def _readable_scopes(
        self,
        access: MemoryAccessContext,
    ) -> list[ScopeRef]:

        if (
            "mode" not in access.model_fields_set
            and self.config.default_mode.value == "off"
        ):
            return []
        if not self.config.enabled or not access.is_saved_chat:
            return []

        return [scope for scope in access.allowed_scopes if access.can_read(scope)]

    def _can_write(
        self,
        access: MemoryAccessContext,
        scope: ScopeRef,
    ) -> bool:

        return self.config.enabled and access.can_write(scope)

    def ask(self, text: str, access: MemoryAccessContext) -> MemoryResult:
        """Resolve a question, including a reference to the current chat topic."""
        if not text.strip():
            raise ValueError("Empty memory question")
        try:
            return self.planner.ask(self, text, access)
        except Exception as error:
            self.working.set(access, None)
            result = MemoryResult(query=MemoryQuery(text=text))
            result.diagnostics.degraded = True
            result.diagnostics.warnings.append(
                f"memory_planning_failed:{type(error).__name__}"
            )
            return result

    def recall(
        self,
        query: MemoryQuery,
        access: MemoryAccessContext,
    ) -> MemoryResult:

        if not self._readable_scopes(access):
            return MemoryResult(query=query)

        try:
            retrieval = self.retriever.retrieve(
                self.planner.plan(query),
                access,
            )

            return self.ranker.rank(retrieval)

        except Exception as error:
            result = MemoryResult(query=query)

            result.diagnostics.degraded = True

            result.diagnostics.warnings.append(
                f"memory_recall_failed:{type(error).__name__}"
            )

            return result

    def inspect(
        self,
        access: MemoryAccessContext,
        *,
        statuses: Sequence[MemoryStatus] | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> InspectionResult:

        if not 1 <= limit <= 100:
            raise ValueError("Invalid inspection limit")

        if offset < 0:
            raise ValueError("Invalid inspection offset")

        result = InspectionResult(
            limit=limit,
            offset=offset,
        )

        scopes = self._readable_scopes(access)

        if not scopes:
            return result

        with self.repository.read_transaction():
            result.total = self.repository.count(
                scopes=scopes,
                statuses=statuses,
            )

            result.records = self.repository.list_records(
                scopes=scopes,
                statuses=statuses,
                limit=limit,
                offset=offset,
            )

        result.authorized = True

        return result

    def forget(
        self,
        logical_id: UUID,
        access: MemoryAccessContext,
    ) -> ForgetResult:

        result = self.forgetting.forget(logical_id, access)
        if result.deleted_records:
            self.working.forget(logical_id)
        return result

    def confirm(
        self,
        record_id: UUID,
        access: MemoryAccessContext,
    ) -> MemoryRecord | None:

        if not self._readable_scopes(access):
            return None

        return self.maintenance.confirm(
            record_id,
            access,
        )

    def accept_replacement(
        self, pending_id: UUID, expected_id: UUID, access: MemoryAccessContext
    ):
        if not self._readable_scopes(access):
            return None
        return self.maintenance.accept_replacement(pending_id, expected_id, access)

    def retry_vectors(self, access: MemoryAccessContext):
        return self.consolidator.sync.retry(
            scopes=[s for s in self._readable_scopes(access) if access.can_write(s)]
        )

    def reject(
        self,
        record_id: UUID,
        access: MemoryAccessContext,
    ) -> MemoryRecord | None:

        if not self._readable_scopes(access):
            return None

        return self.maintenance.reject(
            record_id,
            access,
        )

    def restore(
        self,
        record_id: UUID,
        access: MemoryAccessContext,
    ) -> MemoryRecord | None:

        if not self._readable_scopes(access):
            return None

        return self.maintenance.restore(
            record_id,
            access,
        )

    def maintain(
        self,
        access: MemoryAccessContext,
    ) -> MaintenanceResult:

        if not self._readable_scopes(access):
            return MaintenanceResult()
        return self.maintenance.maintain(access)

    def mark_used(
        self,
        record_ids: Sequence[UUID],
        access: MemoryAccessContext,
    ) -> None:

        scopes = self._readable_scopes(access)

        if not scopes or not record_ids:
            return

        self.repository.mark_accessed(
            list(dict.fromkeys(record_ids)),
            scopes=scopes,
            at=utc_now(),
        )

    def _process_write(
        self,
        route: MemoryRoute,
        access: MemoryAccessContext,
        scope: ScopeRef,
        *,
        context: Sequence[str] = (),
    ) -> ObservationResult:

        started = perf_counter()

        if "mode" not in access.model_fields_set:
            access = access.model_copy(update={"mode": self.config.default_mode})
        decision = self.policy.evaluate(
            route,
            access,
            scope,
        )

        result = ObservationResult(
            route=route,
            policy=decision,
        )

        try:
            if route.intent == MemoryIntent.FORGET:
                result.requires_action = (
                    decision.allow_forget and scope in access.allowed_scopes
                )
                return result

            if route.intent == MemoryIntent.INSPECT:
                result.requires_action = decision.allow_inspection
                return result

            if not decision.allow_extraction:
                return result

            if not self._can_write(access, scope):
                return result

            if not route.payload.strip():
                result.warnings.append("empty_memory_payload")

                return result

            event_key = None
            if access.message_id and access.chat_id:
                event_key = hashlib.sha256(
                    json.dumps(
                        [
                            access.user_id,
                            access.chat_id,
                            access.message_id,
                            scope.scope_type.value,
                            scope.scope_id,
                        ],
                        ensure_ascii=False,
                    ).encode()
                ).hexdigest()
                if self.repository.seen_message(event_key, access.message_revision):
                    result.warnings.append("already_processed")
                    result.writes.results.append(
                        MemoryWriteResult(
                            candidate_id=uuid4(),
                            operation=MemoryOperation.IGNORE,
                            success=True,
                            reason="already_processed",
                        )
                    )
                    return result

            request = ExtractionRequest(
                text=route.payload,
                access=access,
                scope=scope,
                mode=decision.extraction_mode,
                context=tuple(context),
            )

            extraction = self.extractor.extract(
                request,
                decision,
            )

            result.extracted_candidates = len(extraction.candidates)

            result.degraded = extraction.degraded

            result.warnings.extend(extraction.warnings)

            if not extraction.candidates and route.explicit:
                result.warnings.append("no_supported_facts")
            # Two conflicting assertions in one turn require a human choice.
            values = {}
            for accepted in extraction.candidates:
                m = accepted.memory
                values.setdefault(m.identity_hash, set()).add(m.content_hash)
            proposals = [
                (a.memory, a.requires_review or len(values[a.memory.identity_hash]) > 1)
                for a in extraction.candidates
            ]
            for write in self.consolidator.consolidate_batch(
                proposals, access, event_key=event_key
            ):
                result.writes.results.append(write)
                result.warnings.extend(write.warnings)
                if write.reason == "already_processed":
                    result.warnings.append(write.reason)
                if not write.success or write.warnings:
                    result.degraded = True
                if write.success and write.operation == MemoryOperation.PENDING:
                    result.requires_action = True

            return result

        except Exception as error:
            result.degraded = True

            result.warnings.append(f"memory_observation_failed:{type(error).__name__}")

            return result

        finally:
            result.elapsed_ms = (perf_counter() - started) * 1000

    def observe(
        self,
        text: str,
        access: MemoryAccessContext,
        scope: ScopeRef,
        *,
        context: Sequence[str] = (),
    ) -> ObservationResult:

        route = self.router.route(text)

        return self._process_write(
            route,
            access,
            scope,
            context=context,
        )

    def remember(
        self,
        text: str,
        access: MemoryAccessContext,
        scope: ScopeRef,
        *,
        context: Sequence[str] = (),
    ) -> ObservationResult:

        route = MemoryRoute(
            intent=MemoryIntent.REMEMBER,
            payload=text.strip(),
            explicit=True,
        )

        return self._process_write(
            route,
            access,
            scope,
            context=context,
        )

    def correct(
        self,
        text: str,
        access: MemoryAccessContext,
        scope: ScopeRef,
        *,
        context: Sequence[str] = (),
    ) -> ObservationResult:

        route = MemoryRoute(
            intent=MemoryIntent.CORRECT,
            payload=text.strip(),
            explicit=True,
        )

        return self._process_write(
            route,
            access,
            scope,
            context=context,
        )
