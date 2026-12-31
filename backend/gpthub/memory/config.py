from pydantic import BaseModel, ConfigDict, Field

from .enums import MemoryMode


class MemoryConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    enabled: bool = True

    default_mode: MemoryMode = MemoryMode.EXPLICIT

    max_candidates_per_message: int = Field(
        default=20,
        ge=1,
    )

    max_content_length: int = Field(
        default=4096,
        ge=1,
    )

    extraction_min_confidence: float = Field(
        default=0.8,
        ge=0,
        le=1,
    )

    semantic_duplicate_threshold: float = Field(
        default=0.92,
        ge=0,
        le=1,
    )

    semantic_related_threshold: float = Field(
        default=0.75,
        ge=0,
        le=1,
    )

    retrieval_top_k: int = Field(default=10, ge=1, le=100)

    max_semantic_comparisons: int = Field(default=3, ge=0, le=10)
    working_memory_ttl: int = Field(default=1800, ge=1)
    working_memory_capacity: int = Field(default=512, ge=1)

    dense_top_k: int = Field(default=30, ge=1)
    lexical_top_k: int = Field(default=30, ge=1)
    structured_top_k: int = Field(default=30, ge=1)

    min_relevance: float = Field(
        default=0.3,
        ge=0,
        le=1,
    )

    rrf_k: int = Field(default=60, ge=1)

    half_life_days: dict[str, float | None] = Field(
        default_factory=lambda: {
            "identity": None,
            "preference": 365.0,
            "interest": 180.0,
            "project_configuration": 60.0,
            "project_state": 14.0,
            "episode": 30.0,
            "procedure": 180.0,
            "goal": 30.0,
            "default": 90.0,
        }
    )
    # Ranking
    min_memory_confidence: float = Field(default=0.8, ge=0, le=1)

    dense_relevance_floor: float = Field(default=0.3, ge=0, lt=1)

    lexical_saturation: float = Field(default=2.0, gt=0)

    relevance_agreement_bonus: float = Field(default=0.1, ge=0, le=1)

    pinned_importance_floor: float = Field(default=0.95, ge=0, le=1)

    stability_decay_multiplier: float = Field(default=2.0, ge=1)
    # Lifecycle

    auto_archive_enabled: bool = False

    archive_freshness_threshold: float = Field(default=0.05, ge=0, le=1)

    archive_importance_threshold: float = Field(default=0.5, ge=0, le=1)

    archive_min_age_days: int = Field(default=180, ge=1)
