from time import perf_counter

from gpthub.memory.config import MemoryConfig
from gpthub.memory.enums import SearchMethod
from gpthub.memory.models import (
    MemoryAccessContext,
    MemoryQuery,
    utc_now,
)
from gpthub.memory.storage.protocols import (
    MemoryRepository,
)

from .dense import DenseRetriever
from .filters import RetrievalFilter
from .fusion import ReciprocalRankFusion
from .lexical import BM25Retriever
from .models import RetrievalResult
from .structured import StructuredRetriever
from .temporal import TemporalRetriever


class HybridRetriever:
    def __init__(
        self,
        repository: MemoryRepository,
        dense: DenseRetriever | None = None,
        structured: StructuredRetriever | None = None,
        lexical: BM25Retriever | None = None,
        temporal: TemporalRetriever | None = None,
        fusion: ReciprocalRankFusion | None = None,
        config: MemoryConfig | None = None,
    ):

        self.repository = repository

        self.config = config or MemoryConfig()

        self.dense = dense

        self.structured = structured or StructuredRetriever()

        self.lexical = lexical or BM25Retriever()

        self.temporal = temporal or TemporalRetriever()

        self.fusion = fusion or ReciprocalRankFusion(k=self.config.rrf_k)

        self.filters = RetrievalFilter()

    def retrieve(
        self,
        query: MemoryQuery,
        access: MemoryAccessContext,
    ) -> RetrievalResult:

        started = perf_counter()

        result = RetrievalResult(query=query)

        diagnostics = result.diagnostics

        try:
            if not self.config.enabled:
                return result

            scopes = self.filters.allowed_scopes(
                query,
                access,
            )

            if not scopes:
                return result

            query = query.model_copy(deep=True)

            if query.predicate:
                query.predicate = self.structured.registry.resolve(query.predicate)

            result.query = query

            if query.predicate:
                recent = not any(
                    (
                        query.subject,
                        query.categories,
                        query.memory_types,
                        query.include_historical,
                        query.as_of,
                        query.time_from,
                        query.time_to,
                    )
                )
                records = self.repository.find_predicate(
                    query.predicate,
                    scopes=scopes,
                    active_only=recent,
                    limit=max(query.top_k, self.config.structured_top_k) * 3
                    if recent
                    and self.structured.is_listing(query.text, query.predicate)
                    else None,
                )
            else:
                records = self.repository.list_records(
                    scopes=scopes,
                    categories=query.categories or None,
                    memory_types=query.memory_types or None,
                )

            now = utc_now()

            eligible = [
                record
                for record in records
                if self.filters.accepts(
                    record,
                    query,
                    scopes,
                    now,
                )
            ]

            diagnostics.filtered_candidates = len(records) - len(eligible)

            if not eligible:
                return result

            results = {}

            structured = self.structured.search(
                query,
                eligible,
                top_k=max(query.top_k, self.config.structured_top_k),
            )

            results[SearchMethod.STRUCTURED] = structured

            diagnostics.structured_candidates = len(structured)

            lexical = self.lexical.search(
                query,
                eligible,
                top_k=self.config.lexical_top_k,
            )

            results[SearchMethod.LEXICAL] = lexical

            diagnostics.lexical_candidates = len(lexical)

            temporal = self.temporal.search(
                query,
                eligible,
                top_k=max(query.top_k, self.config.structured_top_k),
            )

            results[SearchMethod.TEMPORAL] = temporal

            diagnostics.temporal_candidates = len(temporal)

            if self.dense is not None:
                try:
                    dense = self.dense.search(
                        query,
                        eligible,
                        scopes,
                        top_k=self.config.dense_top_k,
                    )

                    results[SearchMethod.DENSE] = dense

                    diagnostics.dense_candidates = len(dense)

                except Exception as error:
                    diagnostics.degraded = True

                    diagnostics.warnings.append(
                        f"dense_retrieval_failed:{type(error).__name__}"
                    )

            fused = self.fusion.fuse(results)

            diagnostics.fused_candidates = len(fused)

            # Повторная проверка записей после поиска:
            # память могла измениться за время вычислений.

            verified = []

            batch = self.repository.get_many(
                [c.record.id for c in fused], scopes=scopes
            )
            for candidate in fused:
                current = batch.get(candidate.record.id)

                if current is None:
                    continue

                if not self.filters.accepts(
                    current,
                    query,
                    scopes,
                    utc_now(),
                ):
                    continue

                candidate.record = current

                verified.append(candidate)

            result.candidates = verified

            diagnostics.returned_candidates = len(verified)

        finally:
            diagnostics.elapsed_ms = (perf_counter() - started) * 1000

        return result
