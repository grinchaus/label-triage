import csv
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np

from annotation_budget import (
    DRAWS, PANEL_SIZES, SEEDS, VOTES, pair_disagreement, panel_check, rank, shuffle_votes, tally,
    training_panels,
)


class VoteTests(unittest.TestCase):
    def test_padding_does_not_create_votes_and_samples_do_not_repeat(self):
        counts = np.array([[4, 1, 0], [1, 4, 3], [0, 0, 5]])
        votes = shuffle_votes(counts, 5, np.random.default_rng(42))
        recovered = tally(votes, 3)
        self.assertTrue(np.all(recovered <= counts))
        np.testing.assert_array_equal(recovered.sum(axis=1), 5)
        np.testing.assert_array_equal(recovered[[0, 2]], counts[[0, 2]])
        with self.assertRaises(ValueError):
            shuffle_votes(counts, 6, np.random.default_rng(42))

    def test_expected_pair_target_survives_subsampling(self):
        votes = np.array([0, 0, 0, 1, 2, 2])
        full = pair_disagreement(tally(votes[None, :], 3))[0]
        self.assertAlmostEqual(full, 11 / 15)
        for size in range(2, 6):
            subsets = np.array(list(combinations(votes, size)))
            self.assertAlmostEqual(pair_disagreement(tally(subsets, 3)).mean(), full)
        with self.assertRaises(ValueError):
            pair_disagreement(np.array([[0, 1]]))

    def test_budget_and_nested_balanced_image_sets(self):
        labels = np.tile(np.arange(10), 200)
        counts = np.tile([11, 40], (len(labels), 1))
        previous = set(range(len(labels)))
        for ids, sample, size in training_panels(counts, labels, np.random.default_rng(9)):
            self.assertEqual(len(ids) * size, VOTES)
            self.assertEqual(int(sample.sum()), VOTES)
            np.testing.assert_array_equal(sample.sum(axis=1), size)
            np.testing.assert_array_equal(np.bincount(labels[ids]), len(ids) // 10)
            self.assertTrue(set(ids) <= previous)
            previous = set(ids)

    def test_holdout_inputs_cannot_change_existing_scores(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100, 4))
        votes = np.tile([[5, 0], [4, 1], [3, 2], [5, 0]], (25, 1))
        pool = rng.normal(size=(30, 4))
        small = rank(x, votes, pool[:5])
        large = rank(x, votes, pool)
        for method in small:
            np.testing.assert_allclose(small[method], large[method][:5])

    def test_unanimous_panels_agree(self):
        for row in panel_check(np.array([[41, 0], [0, 55]]), draws=1):
            self.assertEqual((row["both"], row["either"], row["flips"]), (0, 0, 0))

    def test_reference_and_allocation_controls(self):
        report = Path(__file__).resolve().parents[1] / "report"
        with (report / "annotation_budget.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with (report / "ablation.csv").open(newline="") as stream:
            original = {r["seed"]: r for r in csv.DictReader(stream)
                        if r["method"] == "Full" and r["views"] == "6"}
        expected = {(seed, draw, size, method) for seed in SEEDS for draw in range(DRAWS)
                    for size in PANEL_SIZES for method in ("pair", "threshold")}
        for r in rows:
            if r["panel"] == "full" and r["method"] == "threshold":
                for budget in (80, 400, 800):
                    key = f"found_{budget}"
                    self.assertEqual(r[key], original[r["seed"]][key])
            if int(r["draw"]) >= 0:
                self.assertEqual(int(r["train_votes"]), VOTES)
                expected.remove((int(r["seed"]), int(r["draw"]), int(r["panel"]), r["method"]))
        self.assertFalse(expected)
