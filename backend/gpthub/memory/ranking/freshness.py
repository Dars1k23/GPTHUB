import math
from datetime import datetime

from gpthub.memory.config import MemoryConfig
from gpthub.memory.models import (
    MemoryQuery,
    MemoryRecord,
    utc_now,
)

from .relevance import clamp


class FreshnessEstimator:
    SECONDS_PER_DAY = 86400

    def __init__(
        self,
        config: MemoryConfig | None = None,
    ):
        self.config = config or MemoryConfig()

    def base_half_life(
        self,
        record: MemoryRecord,
    ) -> float | None:

        if record.key is not None and record.key.predicate == "age":
            return self.config.half_life_days.get("age", 90.0)

        half_lives = self.config.half_life_days

        if record.category in half_lives:
            return half_lives[record.category]

        return half_lives.get("default", 90.0)

    def effective_half_life(
        self,
        record: MemoryRecord,
    ) -> float | None:

        base = self.base_half_life(record)

        if base is None:
            return None

        if not math.isfinite(base) or base <= 0:
            raise ValueError("Half-life must be finite and positive")

        multiplier = self.config.stability_decay_multiplier

        return base * (multiplier**record.stability)

    @staticmethod
    def is_historical(
        query: MemoryQuery,
    ) -> bool:

        return any(
            (
                query.include_historical,
                query.as_of is not None,
                query.time_from is not None,
                query.time_to is not None,
            )
        )

    def age_days(
        self,
        record: MemoryRecord,
        now: datetime,
    ) -> float:

        reference = record.last_confirmed_at or record.created_at

        seconds = (now - reference).total_seconds()

        return max(
            0.0,
            seconds / self.SECONDS_PER_DAY,
        )

    def estimate(
        self,
        record: MemoryRecord,
        query: MemoryQuery,
        now: datetime | None = None,
    ) -> float:

        now = now or utc_now()

        if now.utcoffset() is None:
            raise ValueError("Expected timezone-aware datetime")

        if self.is_historical(query):
            return 1.0

        half_life = self.effective_half_life(record)

        if half_life is None:
            return 1.0

        age = self.age_days(
            record,
            now,
        )

        freshness = 2.0 ** (-age / half_life)

        return clamp(freshness)
