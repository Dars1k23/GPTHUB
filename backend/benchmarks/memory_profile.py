"""Non-production benchmark. Run with python -m benchmarks.memory_profile."""

from statistics import median
from time import perf_counter

from gpthub.memory import (
    MemoryAccessContext,
    MemoryQuery,
    ScopeRef,
    create_memory_engine,
)
from gpthub.memory.models import MemoryKey, MemoryRecord
from gpthub.memory.storage import InMemoryVectorStore


class SameVector:
    def embed(self, text):
        return [1.0, 0.0, 0.0]


class CountingModel:
    comparisons = 0

    def generate_json(self, **kwargs):
        self.comparisons += 1
        return {"relation": "unrelated"}


def median_ms(fn, n):
    times = []
    for _ in range(n):
        start = perf_counter()
        fn()
        times.append(1000 * (perf_counter() - start))
    return round(median(times), 2)


def main():
    scope = ScopeRef(scope_type="user", scope_id="u")
    access = MemoryAccessContext(
        user_id="u", chat_id="c", allowed_scopes=[scope], writable_scopes=[scope]
    )
    engine = create_memory_engine()

    def recall():
        result = engine.recall(MemoryQuery(text="Чем я интересуюсь?"), access)
        if result.diagnostics.degraded or len(result.hits) != 10:
            raise RuntimeError("Unexpected search result")

    for i in range(1, 10001):
        engine.repository.add(
            MemoryRecord(
                scope=scope,
                owner_id="u",
                memory_type="semantic",
                key=MemoryKey(
                    subject="user", predicate="interest", cardinality="multiple"
                ),
                value=str(i),
                category="interest",
                content=f"Я интересуюсь темой {i}",
                normalized_value=str(i),
                content_hash=f"c{i}",
                confidence=0.95,
            )
        )
        if i in (100, 1000, 10000):
            print(
                i,
                "recall_ms",
                median_ms(recall, 5),
                "inspect_ms",
                median_ms(lambda: engine.inspect(access), 3),
            )
    model = CountingModel()
    engine = create_memory_engine(
        vector_store=InMemoryVectorStore(3), llm=model, embeddings=SameVector()
    )
    for i in range(31):
        access.message_id = str(i)
        before = model.comparisons
        result = engine.remember(f"Я интересуюсь темой {i}", access, scope)
        if result.saved_count != 1:
            raise RuntimeError("Unexpected write result")
    print("comparisons on last write", model.comparisons - before)


if __name__ == "__main__":
    main()
