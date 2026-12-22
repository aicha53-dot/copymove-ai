import unittest
import numpy as np
from scripts.verify_environment import compare


class TestParity(unittest.TestCase):
    def setUp(self):
        self.ref = (0.6, 1, np.ones((2, 2)), np.full((2, 2), 0.6))

    def test_roundoff(self):
        score, label, mask, prob = self.ref
        result = compare(self.ref, (score + 1e-7, label, mask, prob + 1e-6))
        self.assertEqual(result["mask_flips"], 0)

    def test_reject_drift(self):
        score, label, mask, prob = self.ref
        for other in ((score, 0, mask, prob), (score, label, mask, prob + .01),
                      (score + .01, label, mask, prob), (score, label, mask, prob * np.nan),
                      (score, label, mask, prob[:1])):
            with self.subTest(other=other), self.assertRaises(RuntimeError):
                compare(self.ref, other)
