import tempfile
import unittest
from pathlib import Path

import numpy as np

from mobile import CHECKPOINT, PREDICTIONS
from review import LEARNED, MULTIVIEW, rankers
from transfer import LOW, REFIT, SCALE, TRANSFER, load_mobile, queues


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.source = rng.dirichlet(np.ones(10), size=(120, 6))
        cls.target = rng.dirichlet(np.full(10, .25), size=(120, 6))
        cls.truth = np.arange(120) % 4 == 0
        cls.pool = rng.dirichlet(np.ones(10), size=(40, 6))
        cls.scores = queues(cls.source, cls.target, cls.truth, cls.pool)

    def test_exact_source_and_target_fits(self):
        source = rankers(self.source, self.truth, self.pool)
        target = rankers(self.target, self.truth, self.pool)
        np.testing.assert_allclose(self.scores[TRANSFER], source[LEARNED])
        np.testing.assert_allclose(self.scores[REFIT], target[LEARNED])
        for method in (LOW, MULTIVIEW):
            np.testing.assert_allclose(self.scores[method], target[method])

    def test_target_training_features_cannot_affect_frozen_transfer(self):
        changed = queues(self.source, self.source, self.truth, self.pool)
        np.testing.assert_array_equal(changed[TRANSFER], self.scores[TRANSFER])
        self.assertFalse(np.allclose(changed[SCALE], self.scores[SCALE]))
        self.assertFalse(np.allclose(changed[REFIT], self.scores[REFIT]))

    def test_identical_classifiers_reproduce_source(self):
        both = queues(self.source, self.source, self.truth, self.pool)
        for method in (REFIT, SCALE):
            np.testing.assert_allclose(both[method], both[TRANSFER])

    def test_other_pool_images_cannot_change_scores(self):
        short = queues(self.source, self.target, self.truth, self.pool[:12])
        for method, values in short.items():
            np.testing.assert_allclose(values, self.scores[method][:12])

    def test_reject_stale_or_misaligned_cache(self):
        labels = np.arange(len(self.pool)) % 10
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            for tag, order, p, message in [
                ("other", labels, self.pool, "checkpoint"),
                (CHECKPOINT[1], labels[::-1], self.pool, "order"),
                (CHECKPOINT[1], labels, self.pool[:, :5], "probabilities"),
                (CHECKPOINT[1], labels, np.zeros_like(self.pool), "probabilities"),
            ]:
                with self.subTest(message=message):
                    np.savez(cache / PREDICTIONS, checkpoint=tag, labels=order, probs=p)
                    with self.assertRaisesRegex(ValueError, message):
                        load_mobile(cache, labels)
