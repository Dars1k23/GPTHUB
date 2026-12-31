from .config import MemoryConfig
from .consolidation import (
    ConflictResolver,
    DeduplicationEngine,
    EmbeddingProvider,
    LLMSemanticComparator,
    MemoryConsolidator,
)
from .engine import MemoryEngine
from .extraction import (
    HybridExtractor,
    LLMExtractor,
    StructuredLLM,
)
from .lifecycle import (
    ForgettingEngine,
    MemoryMaintenance,
)
from .policy import MemoryPolicy
from .ranking import MemoryRanker
from .retrieval import (
    DenseRetriever,
    HybridRetriever,
)
from .router import MemoryRouter
from .storage import InMemoryRepository
from .storage.protocols import (
    MemoryRepository,
    MemoryVectorStore,
)


def create_memory_engine(
    *,
    repository: MemoryRepository | None = None,
    vector_store: MemoryVectorStore | None = None,
    embeddings: EmbeddingProvider | None = None,
    llm: StructuredLLM | None = None,
    config: MemoryConfig | None = None,
) -> MemoryEngine:

    config = config if config is not None else MemoryConfig()

    repository = repository if repository is not None else InMemoryRepository()

    if vector_store is not None and embeddings is None:
        raise ValueError("Vector store requires an embedding provider")

    # Router and policy

    router = MemoryRouter()

    policy = MemoryPolicy(config)

    # Extraction

    llm_extractor = LLMExtractor(llm, config=config) if llm is not None else None

    extractor = HybridExtractor(
        llm_extractor=llm_extractor,
        policy=policy,
        config=config,
    )

    # Deduplication

    deduplicator = DeduplicationEngine(
        repository=repository,
        vector_store=vector_store,
        embeddings=embeddings,
        config=config,
    )

    # Conflict resolution

    comparator = LLMSemanticComparator(llm) if llm is not None else None

    resolver = ConflictResolver(
        comparator=comparator,
        config=config,
    )

    # Consolidation

    consolidator = MemoryConsolidator(
        repository=repository,
        deduplicator=deduplicator,
        resolver=resolver,
        vector_store=vector_store,
        embeddings=embeddings,
    )

    # Retrieval

    dense = None

    if vector_store is not None:
        dense = DenseRetriever(
            vector_store=vector_store,
            embeddings=embeddings,
            min_similarity=config.dense_relevance_floor,
        )

    retriever = HybridRetriever(
        repository=repository,
        dense=dense,
        config=config,
    )

    # Ranking

    ranker = MemoryRanker(config)

    # Lifecycle

    forgetting = ForgettingEngine(
        repository=repository,
        sync=consolidator.sync,
        vector_store=vector_store,
    )

    maintenance = MemoryMaintenance(
        repository=repository,
        sync=consolidator.sync,
        config=config,
    )

    # Engine

    return MemoryEngine(
        repository=repository,
        router=router,
        policy=policy,
        extractor=extractor,
        consolidator=consolidator,
        retriever=retriever,
        ranker=ranker,
        forgetting=forgetting,
        maintenance=maintenance,
        config=config,
    )
