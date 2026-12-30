"""Structured diagnostics for context selection and assembly."""

from dataclasses import dataclass, field
from math import isfinite
from time import perf_counter
from typing import Literal


TraceStage = Literal[
    "initial",
    "trim",
    "redistribution",
    "final",
]

TraceDecision = Literal[
    "selected",
    "skipped",
    "removed",
    "included",
    "excluded",
]

TraceReason = Literal[
    "required",
    "highest_utility",
    "exact_duplicate",
    "insufficient_budget",
    "low_utility",
    "template_overflow",
    "redistributed",
    "final_selection",
    "not_selected",
]


def safe_score(value):
    if value is None:
        return None

    value = float(value)

    if not isfinite(value):
        return None

    return value


@dataclass(frozen=True)
class ContextDecision:
    item_ids: tuple[str, ...]
    source: str

    stage: TraceStage
    decision: TraceDecision
    reason: TraceReason

    token_count: int

    relevance: float | None = None
    novelty: float | None = None
    redundancy: float | None = None
    utility: float | None = None

    remaining_tokens: int | None = None

    def to_dict(self) -> dict:
        return {
            "item_ids": list(self.item_ids),
            "source": self.source,
            "stage": self.stage,
            "decision": self.decision,
            "reason": self.reason,
            "estimated_tokens": self.token_count,
            "relevance": safe_score(self.relevance),
            "novelty": safe_score(self.novelty),
            "redundancy": safe_score(self.redundancy),
            "utility": safe_score(self.utility),
            "remaining_tokens": self.remaining_tokens,
        }


@dataclass
class ContextTrace:
    detailed: bool = False
    max_events: int = 2000

    decisions: list[ContextDecision] = field(
        default_factory=list,
        init=False,
    )

    timings_ms: dict[str, float] = field(
        default_factory=dict,
        init=False,
    )

    counters: dict[str, int] = field(
        default_factory=dict,
        init=False,
    )

    dropped_events: int = field(
        default=0,
        init=False,
    )

    _started: float = field(
        default_factory=perf_counter,
        init=False,
        repr=False,
    )

    _stage_starts: dict[str, float] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def __post_init__(self):
        if type(self.max_events) is not int or self.max_events < 0:
            raise ValueError("Invalid trace event limit")

    def start_stage(self, stage: str) -> None:
        if stage in self._stage_starts:
            raise ValueError(f"Stage already started: {stage}")

        self._stage_starts[stage] = perf_counter()

    def finish_stage(self, stage: str) -> None:
        started = self._stage_starts.pop(
            stage,
            None,
        )

        if started is None:
            raise ValueError(f"Stage was not started: {stage}")

        elapsed = (perf_counter() - started) * 1000

        self.timings_ms[stage] = self.timings_ms.get(stage, 0.0) + elapsed

    def record(
        self,
        *,
        group,
        stage: TraceStage,
        decision: TraceDecision,
        reason: TraceReason,
        novelty: float | None = None,
        redundancy: float | None = None,
        utility: float | None = None,
        remaining_tokens: int | None = None,
    ) -> None:

        key = f"{stage}.{decision}.{reason}"

        self.counters[key] = self.counters.get(key, 0) + 1

        if not self.detailed:
            return

        if len(self.decisions) >= self.max_events:
            self.dropped_events += 1
            return

        self.decisions.append(
            ContextDecision(
                item_ids=tuple(item.id for item in group.items),
                source=group.source,
                stage=stage,
                decision=decision,
                reason=reason,
                token_count=group.token_count,
                relevance=group.relevance,
                novelty=novelty,
                redundancy=redundancy,
                utility=utility,
                remaining_tokens=remaining_tokens,
            )
        )

    def rows(self) -> list[dict]:
        return [
            {
                "sequence": index,
                **decision.to_dict(),
            }
            for index, decision in enumerate(
                self.decisions,
                start=1,
            )
        ]

    def summary(self) -> dict:
        return {
            "decision_counts": dict(self.counters),
            "recorded_events": len(self.decisions),
            "dropped_events": self.dropped_events,
            "timings_ms": {
                stage: round(value, 3) for stage, value in self.timings_ms.items()
            },
            "trace_elapsed_ms": round(
                (perf_counter() - self._started) * 1000,
                3,
            ),
        }


def assembly_summary(result) -> dict:
    return {
        "input_budget": result.token_budget,
        "used_tokens": result.token_count,
        "remaining_tokens": result.remaining_tokens,
        "utilization": round(
            result.utilization,
            6,
        ),
        "mandatory_tokens": result.mandatory_tokens,
        "initial_tokens": result.initial_token_count,
        "optional_allocation": dict(result.allocation),
        "estimated_source_usage": dict(result.source_usage),
        "candidate_items": (len(result.selected_ids) + len(result.excluded_ids)),
        "selected_items": len(result.selected_ids),
        "excluded_items": len(result.excluded_ids),
        "redistribution_rounds": (result.redistribution_rounds),
        "redistributed_items": len(result.redistributed_ids),
        "reference_count": len(result.references),
    }
