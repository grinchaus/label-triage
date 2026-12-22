import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from inbox import load_folder, render, shortlist


class ReviewQueueTests(unittest.TestCase):
    def setUp(self):
        self.predictions = np.zeros((3, 6, 10))
        self.predictions[:, :, 3] = 1
        self.names = ["./A.png", "./B.png", "./C.png"]

    def test_tied_scores_keep_input_order_and_honor_budget(self):
        ids, rows = shortlist(self.names, self.predictions, np.array([.3, .7, .7]), 2)
        self.assertEqual(list(ids), [1, 2])
        self.assertEqual(rows[1]["rank"], 2)
        self.assertEqual(rows[1]["top_class"], "cat")
        self.assertEqual(rows[1]["views_for_top"], 6)
        with self.assertRaises(ValueError):
            shortlist(self.names, self.predictions, np.ones(3), 0)

    def test_ranks_use_entire_pool_and_only_the_original_view(self):
        self.predictions[:, 0, 3] = [.6, .2, .8]
        self.predictions[:, 0, 5] = [.4, .8, .2]
        ids, rows = shortlist(self.names, self.predictions, np.array([.1, .2, .9]), 2)
        self.assertEqual(list(ids), [2, 1])
        self.assertEqual([r["low_confidence_rank"] for r in rows], [3, 2])
        self.assertEqual(rows[1]["original_class"], "dog")
        self.assertEqual(rows[1]["original_confidence"], .8)
        self.assertEqual(rows[1]["top_class"], "cat")
        self.assertEqual(rows[1]["views_for_top"], 5)
        page = render(rows, np.zeros((2, 3, 32, 32), dtype=np.uint8), None, 3, self.predictions[ids])
        self.assertIn('data-match="new"', page)
        self.assertIn('data-match="both"', page)
        self.assertEqual(page.count("<meter "), 12)
        self.assertEqual(page.count('<tr class="switch">'), 1)
        self.assertIn('Original</th><td>dog</td>', page)
        self.assertIn('20.0%', page)
        self.assertLess(page.index("./C.png"), page.index("./B.png"))

    def test_preview_escapes_filenames_and_hides_unknown_votes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                load_folder(folder)
            Image.new("L", (72, 48), 127).save(folder / "=<em>.png")
            names, images = load_folder(folder)
            self.assertEqual(images.shape, (1, 3, 32, 32))
            self.assertEqual(names[0], "./=<em>.png")
            _, rows = shortlist(names, self.predictions[:1], np.ones(1), 2)
            page = render(rows, images, None, 1, self.predictions[:1])
            self.assertIn("&lt;em&gt;", page)
            self.assertNotIn("<em>", page)
            self.assertNotIn("Reveal votes", page)
            self.assertIn("data:image/png;base64,", page)

    def test_audit_marks_exactly_eighty_percent_as_consensus(self):
        _, rows = shortlist(self.names, self.predictions, np.ones(3), 2)
        votes = np.array([[4, 1], [3, 2]])
        page = render(rows, np.zeros((2, 3, 32, 32), dtype=np.uint8), votes, 3, self.predictions[:2])
        self.assertIn("Consensus · 80%", page)
        self.assertIn("Disputed · 60%", page)
