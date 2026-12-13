"""Tests de contrat, sans datasets ni entrainement."""
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from src.inference import analyse_image
from src.sift_detector import predict
import json
from src.inference import CONFIG


class TestInference(unittest.TestCase):
    def test_uniforme(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'uniforme.png'
            cv2.imwrite(str(p), np.full((128, 192, 3), 120, np.uint8))
            r, m, o = analyse_image(p)
            self.assertEqual(r['prediction'], 0)
            self.assertEqual(r['score_correspondances'], 0)
            self.assertEqual(m.shape, (128, 192))
            self.assertEqual(o.shape, (128, 192, 3))
            self.assertFalse(m.any())

    def test_equivalence_detecteur(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'copie.png'
            rng = np.random.default_rng(42)
            img = rng.integers(0, 256, (384, 512, 3), dtype=np.uint8)
            img[180:300, 290:410] = img[30:150, 30:150].copy()
            cv2.imwrite(str(p), img)
            cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
            score, pred, mask, count = predict(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cfg)
            r, m, o = analyse_image(p)
            self.assertEqual(r['score_correspondances'], score)
            self.assertEqual(r['prediction'], pred)
            self.assertEqual(r['correspondances_candidates'], count)
            np.testing.assert_array_equal(m, mask)
            self.assertTrue(np.isin(m, [0, 1]).all())
            self.assertEqual(o.shape, img.shape)

    def test_absente(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                analyse_image(Path(d) / 'absente.png')

    def test_illisible(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'invalide.png'
            p.write_text('not an image')
            with self.assertRaises(ValueError):
                analyse_image(p)


if __name__ == '__main__':
    unittest.main()
