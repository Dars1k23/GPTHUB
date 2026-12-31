from gpthub.memory.config import MemoryConfig
from gpthub.memory.models import MemoryRecord

from .relevance import clamp


class ImportanceEstimator:
    def __init__(
        self,
        config: MemoryConfig | None = None,
    ):
        self.config = config or MemoryConfig()

    def estimate(
        self,
        record: MemoryRecord,
    ) -> float:

        importance = record.importance

        if record.pinned:
            importance = max(
                importance,
                self.config.pinned_importance_floor,
            )

        return clamp(importance)
