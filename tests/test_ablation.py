import csv
import json
import unittest
from pathlib import Path

import numpy as np

from ablation import CASCADE, FAMILIES, cascade, compare, features, fit, metrics, policies
from review import LEARNED, order, rankers
from run_cascade import acquire


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.train = rng.dirichlet(np.ones(10), size=(120, 6))
        cls.pool = rng.dirichlet(np.ones(10), size=(80, 6))
        cls.target = np.arange(len(cls.train)) % 4 == 0
        cls.scores = policies(cls.train, cls.target, cls.pool)

    def test_matched_width_and_nonredundant_single_view(self):
        for count in (1, 2, 6):
            x = features(self.pool[:, :count])
            self.assertEqual(x["Matched"].shape, (80, 13))
            self.assertEqual(x["Full"].shape[1], 13 if count == 1 else 16)
        np.testing.assert_array_equal(self.scores["Full", 1], self.scores["Matched", 1])

    def test_scalar_fit_with_positive_slope_preserves_order(self):
        low = np.linspace(.05, .75, 120)
        model = fit(low[:, None], low > .5)
        score = model.predict_proba(low[:, None])[:, 1]
        np.testing.assert_array_equal(order(low), order(score))

    def test_reference_model_and_no_pool_fit(self):
        expected = rankers(self.train, self.target, self.pool)
        np.testing.assert_allclose(self.scores["Full", 6], expected[LEARNED])
        short = policies(self.train, self.target, self.pool[:25])
        for family in FAMILIES:
            for n in (1, 2, 6):
                np.testing.assert_allclose(short[family, n], self.scores[family, n][:25])

    def test_unused_views_cannot_affect_first_pass_or_cascade(self):
        # Alter only views outside the gate and beyond the first two predictions.
        rest = order(self.scores["Matched", 1])[len(self.pool) // 5:]
        edited = self.pool.copy()
        edited[rest, 2:] = self.pool[rest, 2:, ::-1]
        result = policies(self.train, self.target, edited)
        for family in FAMILIES:
            for n in (1, 2):
                np.testing.assert_array_equal(result[family, n], self.scores[family, n])
        np.testing.assert_array_equal(result[CASCADE, 0], self.scores[CASCADE, 0])

    def test_cascade_ties_follow_image_id_and_preserve_tail(self):
        seen = []

        def rescore(indices):
            seen.extend(indices)
            return np.ones(len(indices))

        queue = order(cascade(np.arange(10), rescore))
        self.assertEqual(seen, [8, 9])
        np.testing.assert_array_equal(queue, [8, 9, 7, 6, 5, 4, 3, 2, 1, 0])

    def test_cost_excludes_training_and_counts_reused_original_once(self):
        y = np.arange(8000) % 12 == 0
        scores = {("Confidence", 1): y.astype(float), ("Full", 2): y.astype(float),
                  (CASCADE, 0): y.astype(float)}
        rows = metrics(42, scores, y, train_size=2000)
        self.assertEqual([r["pool_predictions"] for r in rows], [8000, 16000, 16000])
        self.assertEqual([r["train_predictions"] for r in rows], [0, 4000, 12000])

    def test_exchanges_count_both_new_and_dropped_disputes(self):
        left = np.array([4, 3, 2, 1, 0])
        right = np.array([4, 1, 0, 3, 2])
        y = np.array([False, True, False, True, True])
        audit = compare(left, right, y, k=3)
        self.assertEqual(audit["replaced"], 2)
        self.assertEqual(audit["gained"], 2)
        self.assertEqual(audit["lost"], 1)
        self.assertEqual(audit["net"], 1)

    def test_selective_inference_matches_the_replay_without_scoring_the_tail(self):
        requests = []
        all_views = np.concatenate([self.train, self.pool])
        offset = len(self.train)

        def predict(ids, span):
            requests.append((ids, span))
            return all_views[ids, slice(*span)]

        ids = np.arange(len(self.pool)) + offset
        queue, costs = acquire(np.arange(offset), self.target, ids, predict)
        np.testing.assert_array_equal(queue, order(self.scores[CASCADE, 0]))
        self.assertEqual([span for _, span in requests], [(0, 6), (0, 1), (1, 6)])
        np.testing.assert_array_equal(requests[1][0], ids)
        expected = np.sort(order(self.scores["Matched", 1])[:16])
        np.testing.assert_array_equal(requests[2][0], ids[expected])
        self.assertEqual(costs, dict(training=720, pool_original=80, pool_extra=80))

    def test_recorded_raw_image_run_matches_all_cached_budgets(self):
        report = Path(__file__).resolve().parents[1] / "report"
        live = json.loads((report / "cascade.json").read_text())
        with (report / "ablation.csv").open(newline="") as stream:
            records = [r for r in csv.DictReader(stream)
                       if r["method"] == CASCADE and int(r["seed"]) == live["seed"]]
        self.assertEqual(len(records), 1)
        replay = records[0]
        self.assertEqual(live["found"], {k[6:]: int(v) for k, v in replay.items() if k.startswith("found_")})
        costs = live["predictions"]
        self.assertEqual(costs["training"], int(replay["train_predictions"]))
        self.assertEqual(costs["pool_original"] + costs["pool_extra"], int(replay["pool_predictions"]))
