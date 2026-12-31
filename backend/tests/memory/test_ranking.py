import unittest

from datetime import timedelta

from gpthub.memory.config import MemoryConfig

from gpthub.memory.enums import (
    MemoryType,
    MemoryScope,
    SearchMethod,
)

from gpthub.memory.models import (
    MemoryRecord,
    MemoryKey,
    MemoryQuery,
    ScopeRef,
    utc_now,
)

from gpthub.memory.retrieval.models import (
    FusedCandidate,
    RetrievalResult,
)

from gpthub.memory.ranking import (
    RelevanceEstimator,
    ImportanceEstimator,
    FreshnessEstimator,
    MemoryRanker,
)


class TestRanking(unittest.TestCase):
    def setUp(self):

        self.config = MemoryConfig()

        self.scope = ScopeRef(
            scope_type=MemoryScope.USER,
            scope_id="user-1",
        )

        self.now = utc_now()

        self.query = MemoryQuery(text="GPTHUB")

        self.relevance = RelevanceEstimator(self.config)

        self.importance = ImportanceEstimator(self.config)

        self.freshness = FreshnessEstimator(self.config)

        self.ranker = MemoryRanker(self.config)

    def record(
        self,
        content="GPTHUB",
        category="project_state",
        age=0,
        confidence=0.95,
        importance=0.8,
        stability=0.0,
        pinned=False,
        **kwargs,
    ):

        created = self.now - timedelta(days=age)

        return MemoryRecord(
            owner_id="user-1",
            scope=self.scope,
            memory_type=MemoryType.SEMANTIC,
            category=category,
            content=content,
            key=MemoryKey(
                subject="user",
                predicate="project_state",
            ),
            value=content,
            normalized_value=content,
            content_hash=content,
            confidence=confidence,
            importance=importance,
            stability=stability,
            pinned=pinned,
            created_at=created,
            updated_at=created,
            valid_from=created,
            **kwargs,
        )

    def candidate(
        self,
        record=None,
        scores=None,
        fusion_score=0.02,
    ):

        return FusedCandidate(
            record=record or self.record(),
            scores=scores
            if scores is not None
            else {
                SearchMethod.STRUCTURED: 0.9,
            },
            fusion_score=fusion_score,
        )

    def rank(self, candidates, query=None):

        return self.ranker.rank(
            RetrievalResult(
                query=query or self.query,
                candidates=candidates,
            )
        )

    def test_dense_normalization(self):

        self.assertAlmostEqual(
            self.relevance.normalize_dense(0.65),
            0.5,
        )

    def test_dense_below_floor(self):

        self.assertEqual(
            self.relevance.normalize_dense(0.1),
            0.0,
        )

    def test_dense_perfect_match(self):

        self.assertEqual(
            self.relevance.normalize_dense(1.0),
            1.0,
        )

    def test_lexical_normalization(self):

        self.assertAlmostEqual(
            self.relevance.normalize_lexical(2.0),
            0.5,
        )

    def test_lexical_negative(self):

        self.assertEqual(
            self.relevance.normalize_lexical(-1),
            0.0,
        )

    def test_invalid_score(self):

        self.assertEqual(
            self.relevance.normalize_dense(float("nan")),
            0.0,
        )

    def test_structured_only(self):

        candidate = self.candidate(
            scores={
                SearchMethod.STRUCTURED: 0.9,
            }
        )

        self.assertAlmostEqual(
            self.relevance.estimate(
                candidate,
                self.query,
            ),
            0.9,
        )

    def test_agreement_bonus(self):

        candidate = self.candidate(
            scores={
                SearchMethod.STRUCTURED: 0.9,
                SearchMethod.LEXICAL: 2.0,
            }
        )

        self.assertAlmostEqual(
            self.relevance.estimate(
                candidate,
                self.query,
            ),
            0.905,
        )

    def test_temporal_not_semantic(self):

        candidate = self.candidate(
            scores={
                SearchMethod.TEMPORAL: 1.0,
            }
        )

        self.assertEqual(
            self.relevance.estimate(
                candidate,
                self.query,
            ),
            0.0,
        )

    def test_temporal_only_query(self):

        candidate = self.candidate(
            scores={
                SearchMethod.TEMPORAL: 1.0,
            }
        )

        query = MemoryQuery(as_of=self.now)

        self.assertEqual(
            self.relevance.estimate(
                candidate,
                query,
            ),
            1.0,
        )

    def test_importance(self):

        record = self.record(importance=0.6)

        self.assertEqual(
            self.importance.estimate(record),
            0.6,
        )

    def test_pinned_importance(self):

        record = self.record(
            importance=0.4,
            pinned=True,
        )

        self.assertEqual(
            self.importance.estimate(record),
            0.95,
        )

    def test_fresh_memory(self):

        record = self.record(age=0)

        self.assertAlmostEqual(
            self.freshness.estimate(
                record,
                self.query,
                self.now,
            ),
            1.0,
        )

    def test_half_life(self):

        record = self.record(age=14)

        self.assertAlmostEqual(
            self.freshness.estimate(
                record,
                self.query,
                self.now,
            ),
            0.5,
        )

    def test_two_half_lives(self):

        record = self.record(age=28)

        self.assertAlmostEqual(
            self.freshness.estimate(
                record,
                self.query,
                self.now,
            ),
            0.25,
        )

    def test_stability(self):

        record = self.record(
            age=28,
            stability=1.0,
        )

        half_life = self.freshness.effective_half_life(record)
        assert half_life is not None
        self.assertAlmostEqual(half_life, 28.0)

        self.assertAlmostEqual(
            self.freshness.estimate(
                record,
                self.query,
                self.now,
            ),
            0.5,
        )

    def test_identity_no_decay(self):

        record = self.record(
            category="identity",
            age=1000,
        )

        self.assertEqual(
            self.freshness.estimate(
                record,
                self.query,
                self.now,
            ),
            1.0,
        )

    def test_historical_no_decay(self):

        record = self.record(age=1000)

        query = MemoryQuery(
            text="Старый проект",
            include_historical=True,
        )

        self.assertEqual(
            self.freshness.estimate(
                record,
                query,
                self.now,
            ),
            1.0,
        )

    def test_confirmation_resets_age(self):

        record = self.record(
            age=100,
            last_confirmed_at=self.now,
        )

        self.assertEqual(
            self.freshness.estimate(
                record,
                self.query,
                self.now,
            ),
            1.0,
        )

    def test_access_does_not_reset_age(self):

        record = self.record(
            age=14,
            last_accessed_at=self.now,
        )

        self.assertAlmostEqual(
            self.freshness.estimate(
                record,
                self.query,
                self.now,
            ),
            0.5,
        )

    def test_low_relevance_rejected(self):

        candidate = self.candidate(
            record=self.record(
                importance=1.0,
                pinned=True,
            ),
            scores={
                SearchMethod.STRUCTURED: 0.1,
            },
        )

        result = self.rank([candidate])

        self.assertEqual(result.hits, [])

    def test_low_confidence_rejected(self):

        candidate = self.candidate(record=self.record(confidence=0.5))

        result = self.rank([candidate])

        self.assertEqual(result.hits, [])

    def test_utility(self):

        candidate = self.candidate()

        result = self.rank([candidate])

        self.assertAlmostEqual(
            result.hits[0].utility,
            0.89,
            places=5,
        )

    def test_ranking_order(self):

        old = self.candidate(
            record=self.record(
                content="Old",
                age=100,
            )
        )

        recent = self.candidate(
            record=self.record(
                content="Recent",
                age=0,
            )
        )

        result = self.rank([old, recent])

        self.assertEqual(
            result.hits[0].record.content,
            "Recent",
        )

    def test_top_k(self):

        candidates = [
            self.candidate(record=self.record(content=f"Memory {i}")) for i in range(10)
        ]

        result = self.rank(
            candidates,
            MemoryQuery(
                text="Memory",
                top_k=3,
            ),
        )

        self.assertEqual(
            len(result.hits),
            3,
        )

    def test_empty_candidates(self):

        result = self.rank([])

        self.assertEqual(result.hits, [])

    def test_scores_preserved(self):

        candidate = self.candidate(
            scores={
                SearchMethod.STRUCTURED: 0.9,
                SearchMethod.DENSE: 0.8,
                SearchMethod.LEXICAL: 3.0,
            },
            fusion_score=0.05,
        )

        result = self.rank([candidate])

        hit = result.hits[0]

        self.assertEqual(hit.dense_score, 0.8)
        self.assertEqual(hit.lexical_score, 3.0)
        self.assertEqual(hit.structured_score, 0.9)
        self.assertEqual(hit.fusion_score, 0.05)

    def test_diagnostics(self):

        candidate = self.candidate(record=self.record(confidence=0.2))

        result = self.rank([candidate])

        self.assertEqual(
            result.diagnostics.filtered_candidates,
            1,
        )

        self.assertEqual(
            result.diagnostics.returned_candidates,
            0,
        )


if __name__ == "__main__":
    unittest.main()
