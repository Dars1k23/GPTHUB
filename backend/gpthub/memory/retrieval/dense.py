from gpthub.memory.enums import SearchMethod

from gpthub.memory.models import (
    MemoryQuery,
    MemoryRecord,
    ScopeRef,
)

from gpthub.memory.storage.protocols import (
    MemoryVectorStore,
)

from gpthub.memory.consolidation.deduplication import (
    EmbeddingProvider,
)

from .models import SearchHit


class DenseRetriever:
    def __init__(
        self,
        vector_store: MemoryVectorStore,
        embeddings: EmbeddingProvider,
        min_similarity: float = 0.3,
    ):
        self.vector_store = vector_store
        self.embeddings = embeddings

        self.min_similarity = min_similarity

    def search(
        self,
        query: MemoryQuery,
        records: list[MemoryRecord],
        scopes: list[ScopeRef],
        top_k: int = 30,
    ) -> list[SearchHit]:

        if not records or not scopes:
            return []

        if not query.text.strip():
            return []

        vector = self.embeddings.embed(query.text)

        eligible = {record.id: record for record in records}

        raw_hits = self.vector_store.search(
            vector,
            scopes=scopes,
            top_k=top_k * 3,
            min_score=self.min_similarity,
        )

        hits = []

        seen = set()

        for record_id, score in raw_hits:
            if record_id in seen:
                continue

            record = eligible.get(record_id)

            if record is None:
                continue

            seen.add(record_id)

            hits.append(
                SearchHit(
                    record=record,
                    method=SearchMethod.DENSE,
                    score=score,
                )
            )

        hits.sort(
            key=lambda hit: (
                -hit.score,
                str(hit.record.id),
            )
        )

        return hits[:top_k]
