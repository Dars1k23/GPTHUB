from dataclasses import dataclass, field
from time import perf_counter

from gpthub.memory.config import MemoryConfig
from gpthub.memory.enums import ExtractionMethod, ExtractionMode
from gpthub.memory.models import MemoryCandidate
from gpthub.memory.policy import (
    MemoryPolicy,
    PolicyDecision,
)

from .guard import ExtractionGuard
from .merger import CandidateMerger
from .normalizer import NormalizedMemory
from .protocols import (
    ExtractionRequest,
    MemoryExtractor,
)
from .rules import RuleBasedExtractor
from .validator import EvidenceValidator


@dataclass(frozen=True, slots=True)
class AcceptedMemory:
    memory: NormalizedMemory

    requires_review: bool = False


@dataclass(slots=True)
class HybridExtractionResult:
    candidates: list[AcceptedMemory] = field(default_factory=list)

    warnings: list[str] = field(default_factory=list)

    rule_candidates: int = 0
    llm_candidates: int = 0

    duplicates: int = 0
    rejected: int = 0

    llm_used: bool = False
    degraded: bool = False

    elapsed_ms: float = 0.0


class HybridExtractor:
    TRIVIAL_MESSAGES = {
        "спасибо",
        "привет",
        "пока",
        "ок",
        "окей",
        "хорошо",
        "понял",
        "отлично",
        "да",
        "нет",
        "thanks",
        "hello",
        "hi",
        "ok",
        "okay",
        "yes",
        "no",
    }

    def __init__(
        self,
        llm_extractor: MemoryExtractor | None = None,
        rule_extractor: MemoryExtractor | None = None,
        policy: MemoryPolicy | None = None,
        merger: CandidateMerger | None = None,
        config: MemoryConfig | None = None,
    ):
        self.config = config if config is not None else MemoryConfig()

        self.policy = policy if policy is not None else MemoryPolicy(self.config)

        self.rules = (
            rule_extractor if rule_extractor is not None else RuleBasedExtractor()
        )

        self.llm = llm_extractor

        self.merger = merger if merger is not None else CandidateMerger()

        self.guard = ExtractionGuard()
        self.validator = EvidenceValidator()

    @staticmethod
    def coverage(
        text: str,
        candidates: list[MemoryCandidate],
    ) -> float:

        if not text:
            return 0.0

        intervals = []

        for candidate in candidates:
            evidence = candidate.source.evidence

            if not evidence:
                continue

            start = text.find(evidence)

            if start >= 0:
                intervals.append((start, start + len(evidence)))

        if not intervals:
            return 0.0

        intervals.sort()

        total = 0
        left, right = intervals[0]

        for start, end in intervals[1:]:
            if start <= right:
                right = max(right, end)

            else:
                total += right - left
                left, right = start, end

        total += right - left

        return min(1.0, total / len(text))

    def _should_use_llm(
        self,
        request: ExtractionRequest,
        candidates: list[MemoryCandidate],
    ) -> bool:

        if self.llm is None:
            return False

        text = request.text.strip()

        normalized = text.casefold().rstrip(".!?").strip()

        if normalized in self.TRIVIAL_MESSAGES:
            return False

        coverage = self.coverage(
            text,
            candidates,
        )

        if request.mode == ExtractionMode.EXPLICIT:
            return coverage < 0.9

        if coverage >= 0.9:
            return False

        if text.endswith("?") and not candidates:
            return False

        return True

    def extract(
        self,
        request: ExtractionRequest,
        decision: PolicyDecision,
    ) -> HybridExtractionResult:

        started = perf_counter()

        result = HybridExtractionResult()

        try:
            if not decision.allow_extraction:
                return result

            if request.mode != decision.extraction_mode:
                result.warnings.append("extraction_mode_mismatch")

                return result

            guard = self.guard.evaluate(request)

            if not guard.allowed:
                result.warnings.append(guard.reason)

                return result

            rules = self.rules.extract(request)

            result.rule_candidates = len(rules.candidates)
            if result.rule_candidates > self.config.max_candidates_per_message:
                result.warnings.append("candidate_limit_exceeded")
                return result

            result.warnings.extend(rules.warnings)

            result.degraded = rules.degraded

            candidates = list(rules.candidates)

            if self._should_use_llm(
                request,
                candidates,
            ):
                result.llm_used = True

                semantic = self.llm.extract(request)

                result.llm_candidates = len(semantic.candidates)

                candidates.extend(semantic.candidates)

                result.warnings.extend(semantic.warnings)

                result.degraded = result.degraded or semantic.degraded

            validated = []
            reviews = {}

            for candidate in candidates:
                evidence = self.validator.validate(
                    candidate,
                    request,
                )

                if not evidence.valid:
                    result.rejected += 1

                    result.warnings.append(evidence.reason)

                    continue

                policy = self.policy.evaluate_candidate(
                    candidate,
                    request.access,
                    decision,
                )

                if not policy.accepted:
                    result.rejected += 1

                    result.warnings.append(policy.reason)

                    continue

                validated.append(candidate)

                # Free-form model output stays a proposal until confirmed.
                reviews[candidate.id] = (
                    policy.requires_review
                    or candidate.source.extraction_method == ExtractionMethod.LLM
                )

            merged = self.merger.merge(validated)

            result.duplicates = merged.duplicates

            result.rejected += merged.rejected

            if len(merged.candidates) > self.config.max_candidates_per_message:
                result.warnings.append("candidate_limit_exceeded")
                return result
            for memory in merged.candidates:
                result.candidates.append(
                    AcceptedMemory(
                        memory=memory,
                        requires_review=reviews.get(
                            memory.candidate.id,
                            False,
                        ),
                    )
                )

        finally:
            result.elapsed_ms = (perf_counter() - started) * 1000

        return result
