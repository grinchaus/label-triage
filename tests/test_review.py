import unittest

import numpy as np

from review import (
    LEARNED, RANDOM, disputed, entropy, evaluate, order, rankers, recall_difference, split,
)
from sources import count_votes


class ReviewTests(unittest.TestCase):
    def test_exactly_eighty_percent_is_not_disputed(self):
        votes = np.array([[8, 2], [79, 21], [0, 3]])
        np.testing.assert_array_equal(disputed(votes), [False, True, False])
        with self.assertRaises(ValueError):
            disputed(np.array([[0, 0]]))

    def test_audit_threshold_is_strict_and_configurable(self):
        votes = np.array([[7, 3], [8, 2], [9, 1]])
        np.testing.assert_array_equal(disputed(votes, threshold=70), [False, False, False])
        np.testing.assert_array_equal(disputed(votes, threshold=90), [True, True, False])
        for invalid in (0, 101, 0.8):
            with self.assertRaises(ValueError):
                disputed(votes, threshold=invalid)

    def test_attention_filter_and_index_alignment(self):
        rows = []
        for user, correct in [("A", 8), ("B", 7)]:
            for i in range(10):
                rows.append(dict(annotator_id=user, is_attn_check="1",
                                 true_label="0", chosen_label=str(int(i >= correct))))
            rows.append(dict(annotator_id=user, is_attn_check="0", true_label="7",
                             chosen_label="8", cifar10_test_test_idx="0"))
        raw, filtered, excluded = count_votes(rows, np.array([7]))
        self.assertEqual((raw[0, 8], filtered[0, 8], excluded), (2, 1, 1))
        with self.assertRaisesRegex(ValueError, "labels disagree"):
            count_votes(rows, np.array([8]))

    def test_split_is_deterministic_disjoint_and_stratified(self):
        labels = np.tile(np.arange(10), 1000)
        train, pool = split(labels)
        self.assertFalse(np.intersect1d(train, pool).size)
        np.testing.assert_array_equal(np.union1d(train, pool), np.arange(len(labels)))
        np.testing.assert_array_equal(np.bincount(labels[train]), np.full(10, 200))
        np.testing.assert_array_equal(split(labels)[1], pool)

    def test_ranking_ties_and_budget(self):
        scores = np.zeros(100)
        scores[4] = scores[1] = 3.0
        np.testing.assert_array_equal(order(scores)[:3], [1, 4, 0])
        disputed_ids = np.isin(np.arange(100), [4, 10, 20, 50])
        rows = evaluate({"demo": scores}, disputed_ids)
        displayed = {r["method"]: r for r in rows if r["budget_pct"] == 5}
        self.assertEqual(displayed["demo"]["precision"], 0.2)
        self.assertEqual(displayed["demo"]["recall"], 0.25)
        self.assertEqual(displayed[RANDOM]["found"], 0.2)
        self.assertEqual(displayed["demo"]["lift"], 5.0)

    def test_no_pool_statistics_in_training(self):
        rng = np.random.default_rng(42)
        p = rng.dirichlet(np.ones(10), size=(140, 6))
        y = np.arange(100) % 4 == 0
        short = rankers(p[:100], y, p[100:120])
        long = rankers(p[:100], y, p[100:])
        self.assertIn(LEARNED, short)
        for key in short:
            np.testing.assert_allclose(short[key], long[key][:20])

    def test_stable_entropy_and_identical_queues(self):
        self.assertAlmostEqual(entropy(np.array([1.0, 0.0])), 0.0)
        scores = np.arange(100)
        interval = recall_difference(scores, scores, scores % 4 == 0, k=10, repeats=100)
        np.testing.assert_array_equal(interval, [0.0, 0.0])
