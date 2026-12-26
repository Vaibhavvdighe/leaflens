"""Regression checks which do not require model weights or network access."""
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from inference import read_config, preprocess, rank_scores, predict_scores

CONFIG = read_config(Path(__file__).with_name("model_config.json"))
LABELS = CONFIG["class_labels"]


class StubModel:
    def __init__(self, output):
        self.output = output

    def predict(self, batch, verbose=0):
        assert batch.shape == (1, 128, 128, 3)
        return np.asarray([self.output])


class InferenceTests(unittest.TestCase):
    def test_original_preprocessing_keeps_raw_pixels(self):
        image = Image.new("RGB", (2, 2), (40, 125, 234))
        pixels = preprocess(image, CONFIG)
        self.assertEqual(pixels.shape, (128, 128, 3))
        self.assertEqual(pixels.dtype, np.float32)
        np.testing.assert_array_equal(pixels[0, 0], [40, 125, 234])

    def test_crop_mismatch_preserves_unfiltered_global_match(self):
        scores = np.zeros(38)
        scores[8], scores[20], scores[21], scores[22] = .725, .12, .1, .055
        result = rank_scores(LABELS, scores, "Potato")
        self.assertTrue(result["mismatch"])
        self.assertEqual(result["top"]["crop"], "Corn")
        self.assertEqual(result["top"]["condition"], "Common Rust")
        self.assertAlmostEqual(result["top"]["score"], .725)
        self.assertAlmostEqual(result["crop_matches"][0]["score"], .12)
        self.assertEqual(result["selected_top"], result["crop_matches"][0])
        self.assertEqual(result["selected_top"]["crop"], "Potato")
        self.assertEqual(result["ranked"][0], result["top"])
        self.assertIsNone(rank_scores(LABELS, scores)["selected_top"])
        agreed = rank_scores(LABELS, scores, "Corn")
        self.assertFalse(agreed["mismatch"])
        self.assertEqual(agreed["selected_top"], agreed["top"])

    def test_close_result_flag(self):
        scores = np.zeros(38)
        scores[20], scores[21] = .53, .47
        self.assertTrue(rank_scores(LABELS, scores, "Potato")["low_or_close"])

    def test_output_shape_and_probabilities(self):
        image = Image.new("RGB", (128, 128))
        scores = np.zeros(38)
        scores[20] = 1
        self.assertEqual(predict_scores(StubModel(scores), image, CONFIG)[20], 1)
        with self.assertRaises(ValueError):
            predict_scores(StubModel([1, 0]), image, CONFIG)
        with self.assertRaises(ValueError):
            predict_scores(StubModel([2]*38), image, CONFIG)


if __name__ == "__main__":
    unittest.main()
