from gpthub.memory.enums import (
    MemoryOperation,
    MemorySourceType,
    MemoryStatus,
    VerificationStatus,
)
from gpthub.memory.extraction.normalizer import (
    NormalizedMemory,
)
from gpthub.memory.models import (
    MemoryAccessContext,
    MemoryRecord,
    MemoryWriteResult,
    utc_now,
)
from gpthub.memory.storage.protocols import (
    MemoryRepository,
    MemoryVectorStore,
)

from ..vector_sync import VectorSync
from .conflicts import ConflictResolver
from .deduplication import (
    DeduplicationEngine,
    DeduplicationResult,
    EmbeddingProvider,
)
from .versioning import VersionManager


class MemoryConsolidator:
    def __init__(
        self,
        repository: MemoryRepository,
        deduplicator: DeduplicationEngine,
        resolver: ConflictResolver | None = None,
        vector_store: MemoryVectorStore | None = None,
        embeddings: EmbeddingProvider | None = None,
    ):
        self.repository = repository
        self.deduplicator = deduplicator

        self.resolver = resolver or ConflictResolver()

        self.vector_store = vector_store
        self.embeddings = embeddings

        self.versioning = VersionManager()
        self.sync = VectorSync(repository, vector_store, embeddings)

    def _create(
        self,
        memory: NormalizedMemory,
        access: MemoryAccessContext,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        target_id=None,
    ) -> MemoryRecord:

        candidate = memory.candidate

        now = utc_now()

        self.repository.add_source(candidate.source)

        metadata = {
            **candidate.metadata,
            "identity_hash": memory.identity_hash,
        }

        if target_id is not None:
            metadata["conflict_target_id"] = str(target_id)

        record = MemoryRecord(
            owner_id=access.user_id,
            scope=candidate.scope,
            memory_type=candidate.memory_type,
            category=candidate.category,
            content=candidate.content,
            key=memory.key,
            value=candidate.value,
            normalized_value=(memory.normalized_value),
            content_hash=memory.content_hash,
            importance=candidate.importance,
            confidence=min(
                candidate.confidence,
                candidate.source.confidence,
            ),
            stability=candidate.stability,
            pinned=candidate.pinned,
            verification_status=(candidate.verification_status),
            status=status,
            created_at=now,
            updated_at=now,
            valid_from=(candidate.valid_from or now),
            valid_to=candidate.valid_to,
            expires_at=candidate.expires_at,
            last_confirmed_at=now if status == MemoryStatus.ACTIVE else None,
            source_ids=[candidate.source.id],
            metadata=metadata,
        )

        return self.repository.add(record)

    def _reinforce(
        self,
        existing: MemoryRecord,
        memory: NormalizedMemory,
    ) -> MemoryRecord:

        candidate = memory.candidate

        source = candidate.source

        sources = self.repository.get_sources(
            existing.id,
            scopes=[existing.scope],
        )

        for previous in sources:
            if previous.id == source.id:
                return existing

            if (
                source.message_id is not None
                and previous.message_id == source.message_id
                and previous.chat_id == source.chat_id
                and previous.actor_id == source.actor_id
                and previous.source_digest == source.source_digest
            ):
                return existing

        self.repository.add_source(source)

        now = utc_now()

        data = existing.model_dump()

        data.update(
            confidence=max(
                existing.confidence,
                min(
                    candidate.confidence,
                    source.confidence,
                ),
            ),
            importance=max(
                existing.importance,
                candidate.importance,
            ),
            stability=max(
                existing.stability,
                candidate.stability,
            ),
            expires_at=(
                candidate.expires_at
                if existing.key
                and existing.key.predicate == "age"
                and candidate.expires_at
                else existing.expires_at
            ),
            updated_at=max(
                now,
                existing.updated_at,
            ),
            last_confirmed_at=max(
                source.observed_at,
                existing.last_confirmed_at or existing.created_at,
            ),
            source_ids=[
                *existing.source_ids,
                source.id,
            ],
        )

        if (
            source.source_type == MemorySourceType.EXPLICIT
            and candidate.verification_status == VerificationStatus.CONFIRMED
        ):
            data["verification_status"] = VerificationStatus.CONFIRMED

        updated = MemoryRecord.model_validate(data)

        return self.repository.update(updated)

    def _supersede(
        self,
        existing: MemoryRecord,
        memory: NormalizedMemory,
    ) -> MemoryRecord:

        self.repository.add_source(memory.candidate.source)

        previous, current = self.versioning.supersede(
            existing,
            memory,
        )

        self.repository.update(previous)

        return self.repository.add(current)

    def _plan(self, memory, review):
        """Expensive operations run outside the write transaction."""
        if (
            review
            or self.resolver.comparator is None
            or not self.resolver.config.max_semantic_comparisons
        ):
            return None, []
        matches = self.deduplicator.find(memory)
        if matches.exact or matches.structured:
            return None, matches.warnings
        return self.resolver.resolve(memory, matches), matches.warnings

    def _apply(self, memory, access, review, plan):
        candidate = memory.candidate
        # Always re-check the structured identity under the write lock.
        matches = DeduplicationResult(exact=self.deduplicator.find_exact(memory))
        if not matches.exact:
            matches.structured = self.deduplicator.find_structured(memory)
        decision, warnings = plan
        if matches.exact or matches.structured or decision is None:
            decision = self.resolver.resolve(memory, matches, requires_review=review)
        target = None
        if decision.target_id is not None:
            target = self.repository.get(decision.target_id, scopes=[candidate.scope])
            if target is None or not target.is_active():
                raise ValueError("Stale consolidation decision")
        operation = decision.operation
        if operation == MemoryOperation.CREATE:
            record = self._create(memory, access)
        elif operation == MemoryOperation.PENDING:
            record = self._create(
                memory,
                access,
                status=MemoryStatus.PENDING,
                target_id=decision.target_id,
            )
        elif operation == MemoryOperation.REINFORCE and target is not None:
            record = self._reinforce(target, memory)
        elif operation == MemoryOperation.SUPERSEDE and target is not None:
            record = self._supersede(target, memory)
        elif operation == MemoryOperation.IGNORE:
            return MemoryWriteResult(
                candidate_id=candidate.id,
                operation=operation,
                success=True,
                reason=decision.reason,
            ), None
        else:
            raise ValueError("Invalid consolidation decision")

        if decision.related_ids:
            related = self.repository.get_many(
                decision.related_ids, scopes=[candidate.scope]
            )
            record.metadata["related_ids"] = [
                str(i) for i, r in related.items() if r.is_active()
            ]
            record = self.repository.update(record)
        return MemoryWriteResult(
            candidate_id=candidate.id,
            operation=operation,
            success=True,
            record_id=record.id,
            logical_id=record.logical_id,
            reason=decision.reason,
            warnings=warnings,
        ), record

    def consolidate_batch(self, proposals, access, *, event_key=None):
        """One message, one transaction. Duplicate delivery never reports a new save."""

        def ignored(reason, success=False):
            return [
                MemoryWriteResult(
                    candidate_id=m.candidate.id,
                    operation=MemoryOperation.IGNORE,
                    success=success,
                    reason=reason,
                )
                for m, _ in proposals
            ]

        if not proposals:
            return []
        if any(not access.can_write(m.candidate.scope) for m, _ in proposals):
            return ignored("scope_not_writable")
        if any(
            m.candidate.scope.scope_type != "user"
            and (
                m.candidate.scope.scope_type != "project"
                or m.key is None
                or m.key.subject != "project"
                or m.key.predicate
                not in {"context_window", "embedding_model", "vector_database"}
            )
            for m, _ in proposals
        ):
            return ignored("invalid_shared_fact")

        try:
            plans = [self._plan(m, review) for m, review in proposals]
            with self.repository.transaction():
                if event_key and not self.repository.claim_message(
                    event_key, access.message_revision
                ):
                    return ignored("already_processed", success=True)
                applied = [
                    self._apply(m, access, review, plan)
                    for (m, review), plan in zip(proposals, plans)
                ]
        except Exception as exc:
            return ignored(f"consolidation_failed:{type(exc).__name__}")

        for result, record in applied:
            if record and result.operation in (
                MemoryOperation.CREATE,
                MemoryOperation.SUPERSEDE,
            ):
                if record.supersedes_id:
                    result.warnings.extend(
                        self.sync.sync(record.supersedes_id, record.scope)
                    )
                result.warnings.extend(self.sync.sync(record.id, record.scope))
        return [result for result, _ in applied]

    def consolidate(
        self,
        memory: NormalizedMemory,
        access: MemoryAccessContext,
        requires_review: bool = False,
    ) -> MemoryWriteResult:
        return self.consolidate_batch([(memory, requires_review)], access)[0]
