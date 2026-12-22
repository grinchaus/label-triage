import csv
import unittest
from pathlib import Path

import numpy as np

from fusion import fusion
from review import order


class FusionTests(unittest.TestCase):
    def test_interleaving_keeps_first_occurrence_and_ties_use_image_order(self):
        combined = fusion(np.array([4, 3, 2, 1]), np.array([4, 1, 2, 3]))
        np.testing.assert_array_equal(order(combined["alternate"]), [0, 1, 3, 2])
        np.testing.assert_array_equal(order(combined["mean_rank"]), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            fusion(np.ones(4), np.ones(3))

    def test_input_scales_do_not_matter(self):
        x = np.array([1., 3., 7., 8., 4.])
        y = np.array([0., .2, .5, .2, 1.])
        ref = fusion(x, y)
        for key, score in fusion(x * 100, y ** 3).items():
            np.testing.assert_array_equal(score, ref[key])

    def test_single_network_rows_reproduce_transfer_controls(self):
        report = Path(__file__).resolve().parents[1] / "report"
        with (report / "transfer.csv").open(newline="") as stream:
            targets = {(r["seed"], r["target"], r["method"]): r for r in csv.DictReader(stream)}
        with (report / "fusion.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 40)
        for row in rows:
            single = row["method"] in {"resnet", "mobile"}
            self.assertEqual(int(row["pool_predictions"]), 48000 if single else 96000)
            if single:
                target = ("ResNet-20", "Refit") if row["method"] == "resnet" else ("MobileNetV2", "Transfer")
                original = targets[(row["seed"], *target)]
                for key in ("found_80", "found_400", "found_800", "found_1600"):
                    self.assertEqual(original[key], row[key])
