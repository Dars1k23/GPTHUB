from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal
import re

from .lexical_features import (
    LexicalFeatureExtractor,
    merge_features,
    weighted_jaccard,
    weighted_novelty,
)
from gpthub.observability.context_trace import (
    ContextTrace,
    TraceStage,
)


ContextSource = Literal["rag", "history", "memory", "tools"]

SOURCES = ("rag", "history", "memory", "tools")

TermExtractor = Callable[[str], Mapping[Hashable, float]]


# =========================================================
# Context models
# =========================================================


@dataclass(frozen=True)
class ContextItem:
    id: str
    source: ContextSource
    content: str
    token_count: int

    relevance: float = 0.0
    importance: float = 0.0

    required: bool = False
    group_id: str | None = None

    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.id:
            raise ValueError("Context item ID cannot be empty")

        if self.source not in SOURCES:
            raise ValueError(f"Unknown source: {self.source}")

        if not isinstance(self.content, str):
            raise TypeError("Content must be a string")

        if type(self.token_count) is not int or self.token_count < 0:
            raise ValueError("Token count must be a non-negative integer")

        if not 0 <= self.relevance <= 1:
            raise ValueError("Relevance must be between 0 and 1")

        if not 0 <= self.importance <= 1:
            raise ValueError("Importance must be between 0 and 1")

        if self.group_id is not None and not self.group_id:
            raise ValueError("Group ID cannot be empty")


# =========================================================
# Configuration
# =========================================================


@dataclass(frozen=True)
class SelectorConfig:
    relevance_weight: float = 0.65
    novelty_weight: float = 0.35
    redundancy_weight: float = 0.70

    min_token_cost: int = 64
    cost_exponent: float = 0.5

    min_utility: float = 0.0
    history_half_life: float = 5.0

    def __post_init__(self):
        weights = (
            self.relevance_weight,
            self.novelty_weight,
            self.redundancy_weight,
        )

        if any(not isfinite(weight) or not 0 <= weight <= 1 for weight in weights):
            raise ValueError("Weights must be between 0 and 1")

        if abs(self.relevance_weight + self.novelty_weight - 1) > 1e-9:
            raise ValueError("Relevance and novelty weights must sum to 1")

        if type(self.min_token_cost) is not int or self.min_token_cost <= 0:
            raise ValueError("Minimum token cost must be positive")

        if not isfinite(self.cost_exponent) or self.cost_exponent < 0:
            raise ValueError("Invalid cost exponent")

        if not isfinite(self.min_utility) or self.min_utility < 0:
            raise ValueError("Invalid minimum utility")

        if not isfinite(self.history_half_life) or self.history_half_life <= 0:
            raise ValueError("Invalid history half-life")


# =========================================================
# Atomic context groups
# =========================================================


@dataclass(frozen=True)
class ContextGroup:
    items: tuple[ContextItem, ...]

    def __post_init__(self):
        if not self.items:
            raise ValueError("Context group cannot be empty")

        if len({item.source for item in self.items}) != 1:
            raise ValueError("Mixed sources in context group")

    @property
    def source(self):
        return self.items[0].source

    @property
    def token_count(self):
        return sum(item.token_count for item in self.items)

    @property
    def required(self):
        return any(item.required for item in self.items)

    @property
    def relevance(self):
        return max(item.relevance for item in self.items)

    @property
    def importance(self):
        return max(item.importance for item in self.items)


def group_items(items):
    groups = defaultdict(list)
    seen_ids = set()

    for item in items:
        if item.id in seen_ids:
            raise ValueError(f"Duplicate context ID: {item.id}")

        seen_ids.add(item.id)

        if item.group_id is not None:
            key = (
                item.source,
                "group",
                item.group_id,
            )
        else:
            key = (
                item.source,
                "item",
                item.id,
            )

        groups[key].append(item)

    return [ContextGroup(tuple(group)) for group in groups.values()]


# =========================================================
# Baseline feature extractor
# =========================================================


def simple_terms(text: str):
    return {
        term: 1.0
        for term in re.findall(
            r"\w+",
            text.casefold(),
        )
    }


# =========================================================
# Context selector
# =========================================================


class ContextSelector:
    def __init__(
        self,
        config: SelectorConfig | None = None,
        term_extractor: TermExtractor | None = None,
    ):
        self.config = config or SelectorConfig()

        self.term_extractor = (
            term_extractor if term_extractor is not None else LexicalFeatureExtractor()
        )

    # -----------------------------------------------------
    # Baseline similarity
    # -----------------------------------------------------

    @staticmethod
    def jaccard(first: set, second: set) -> float:
        union = first | second

        if not union:
            return 0.0

        return len(first & second) / len(union)

    def novelty(
        self,
        query_terms,
        candidate_terms,
        covered_terms,
    ):
        total_weight = sum(query_terms.values())

        if total_weight <= 0:
            return 0.0

        new_terms = candidate_terms.intersection(query_terms).difference(covered_terms)

        return sum(query_terms[term] for term in new_terms) / total_weight

    # -----------------------------------------------------
    # Weighted similarity
    # -----------------------------------------------------

    def redundancy(
        self,
        candidate_terms,
        selected_terms,
    ):
        return max(
            (
                weighted_jaccard(
                    candidate_terms,
                    terms,
                )
                for terms in selected_terms
            ),
            default=0.0,
        )

    # -----------------------------------------------------
    # RAG utility
    # -----------------------------------------------------

    def rag_utility(
        self,
        relevance,
        novelty,
        token_count,
        redundancy=0.0,
    ):
        config = self.config

        numerator = (
            config.relevance_weight * relevance
            + config.novelty_weight * novelty
            - config.redundancy_weight * redundancy
        )

        denominator = (
            max(
                config.min_token_cost,
                token_count,
            )
            ** config.cost_exponent
        )

        return numerator / denominator

    # -----------------------------------------------------
    # History utility
    # -----------------------------------------------------

    def history_utility(self, group, age):
        recency = 2 ** (-age / self.config.history_half_life)

        return 0.5 * group.relevance + 0.3 * recency + 0.2 * group.importance

    # -----------------------------------------------------
    # Memory utility
    # -----------------------------------------------------

    def memory_utility(self, group):
        freshness_values = [item.metadata.get("freshness", 1.0) for item in group.items]

        if any(not 0 <= value <= 1 for value in freshness_values):
            raise ValueError("Invalid memory freshness")

        freshness = max(freshness_values)

        return 0.5 * group.relevance + 0.3 * group.importance + 0.2 * freshness

    # -----------------------------------------------------
    # Tool utility
    # -----------------------------------------------------

    def tool_utility(self, group):
        return 0.7 * group.relevance + 0.3 * group.importance

    # -----------------------------------------------------
    # Group representation
    # -----------------------------------------------------

    def group_terms(self, group):
        return merge_features(
            *(self.term_extractor(item.content) for item in group.items)
        )

    @staticmethod
    def group_signature(group):
        return tuple(item.content for item in group.items)

    # -----------------------------------------------------
    # Main selection algorithm
    # -----------------------------------------------------

    def select(
        self,
        query,
        groups,
        budget,
        *,
        already_selected=None,
        trace: ContextTrace | None = None,
        stage: TraceStage = "initial",
    ):
        if type(budget) is not int or budget < 0:
            raise ValueError("Invalid selection budget")

        groups = list(groups)

        if not groups:
            return []

        source = groups[0].source

        if any(group.source != source for group in groups):
            raise ValueError("Mixed context sources")

        if any(group.required for group in groups):
            raise ValueError("Required groups must be selected separately")

        selected = []
        remaining = budget
        candidates = list(enumerate(groups))

        previous = [
            group for group in (already_selected or []) if group.source == source
        ]

        query_terms = {}
        candidate_terms = {}
        selected_terms = []
        covered_terms = {}
        seen_signatures = set()

        # ---------------------------------------------
        # Trace helper
        # ---------------------------------------------

        def record(
            group,
            decision,
            reason,
            *,
            novelty=None,
            redundancy=None,
            utility=None,
        ):
            if trace is None:
                return

            trace.record(
                group=group,
                stage=stage,
                decision=decision,
                reason=reason,
                novelty=novelty,
                redundancy=redundancy,
                utility=utility,
                remaining_tokens=remaining,
            )

        # ---------------------------------------------
        # Prepare lexical features
        # ---------------------------------------------

        if source == "rag":
            query_terms = self.term_extractor(query)

            candidate_terms = {
                index: self.group_terms(group) for index, group in candidates
            }

            for group in previous:
                terms = self.group_terms(group)

                selected_terms.append(terms)

                covered_terms = merge_features(
                    covered_terms,
                    terms,
                )

                seen_signatures.add(self.group_signature(group))

        # ---------------------------------------------
        # Candidate evaluation
        # ---------------------------------------------

        def evaluate(index, group):

            if source == "rag":
                terms = candidate_terms[index]

                novelty = weighted_novelty(
                    query_terms,
                    terms,
                    covered_terms,
                )

                redundancy = self.redundancy(
                    terms,
                    selected_terms,
                )

                utility = self.rag_utility(
                    relevance=group.relevance,
                    novelty=novelty,
                    token_count=group.token_count,
                    redundancy=redundancy,
                )

                return utility, novelty, redundancy

            if source == "history":
                age = len(groups) - 1 - index

                return (
                    self.history_utility(group, age),
                    None,
                    None,
                )

            if source == "memory":
                return (
                    self.memory_utility(group),
                    None,
                    None,
                )

            return (
                self.tool_utility(group),
                None,
                None,
            )

        # ---------------------------------------------
        # Greedy iterative selection
        # ---------------------------------------------

        while candidates:
            available = []

            for index, group in candidates:
                if source == "rag":
                    signature = self.group_signature(group)

                    if signature in seen_signatures:
                        record(
                            group,
                            "skipped",
                            "exact_duplicate",
                        )
                        continue

                if group.token_count > remaining:
                    record(
                        group,
                        "skipped",
                        "insufficient_budget",
                    )
                    continue

                available.append((index, group))

            # Budget only decreases within this call.
            # Removed candidates cannot become eligible.

            candidates = available

            if not candidates:
                break

            scored_candidates = [
                (
                    evaluate(index, group),
                    index,
                    group,
                )
                for index, group in candidates
            ]

            best_metrics, best_index, best_group = max(
                scored_candidates,
                key=lambda entry: entry[0][0],
            )

            best_score, best_novelty, best_redundancy = best_metrics

            # -----------------------------------------
            # Stop if no useful RAG candidates remain
            # -----------------------------------------

            if source == "rag" and best_score <= self.config.min_utility:
                for metrics, index, group in scored_candidates:
                    utility, novelty, redundancy = metrics

                    record(
                        group,
                        "skipped",
                        "low_utility",
                        novelty=novelty,
                        redundancy=redundancy,
                        utility=utility,
                    )

                break

            # -----------------------------------------
            # Record selection
            # -----------------------------------------

            record(
                best_group,
                "selected",
                "highest_utility",
                novelty=best_novelty,
                redundancy=best_redundancy,
                utility=best_score,
            )

            selected.append(best_group)

            remaining -= best_group.token_count

            if source == "rag":
                terms = candidate_terms[best_index]

                selected_terms.append(terms)

                covered_terms = merge_features(
                    covered_terms,
                    terms,
                )

                seen_signatures.add(self.group_signature(best_group))

            candidates = [
                (index, group) for index, group in candidates if index != best_index
            ]

        return selected
