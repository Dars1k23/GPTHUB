from gpthub.memory.enums import SearchMethod
from gpthub.memory.models import (
    MemoryQuery,
    MemoryRecord,
)

from .models import SearchHit


class TemporalRetriever:
    def search(
        self,
        query: MemoryQuery,
        records: list[MemoryRecord],
        top_k: int = 30,
    ) -> list[SearchHit]:

        has_temporal_constraint = any(
            (
                query.as_of is not None,
                query.time_from is not None,
                query.time_to is not None,
            )
        )

        if not has_temporal_constraint:
            return []

        hits = []

        for record in records:
            if query.as_of is not None and not record.is_valid_at(query.as_of):
                continue
            if not record.overlaps(query.time_from, query.time_to):
                continue

            hits.append(
                SearchHit(
                    record=record,
                    method=SearchMethod.TEMPORAL,
                    score=1.0,
                )
            )

        hits.sort(
            key=lambda hit: (
                -hit.record.valid_from.timestamp(),
                str(hit.record.id),
            )
        )

        return hits[:top_k]
