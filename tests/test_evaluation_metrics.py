"""Known-answer checks for the scientific metric calculation."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluation_metrics import evaluate_probabilities


class TestEvaluationMetrics(unittest.TestCase):
    def setUp(self):
        self.labels = np.tile(np.arange(8), 2)
        self.perfect = np.eye(8)[self.labels]

    def test_perfect_predictions(self):
        result = evaluate_probabilities(self.labels, self.perfect)
        self.assertEqual(result['accuracy'], 1.0)
        self.assertEqual(result['macro_ovr_auc'], 1.0)
        np.testing.assert_array_equal(result['confusion_matrix'], np.eye(8, dtype=int) * 2)

    def test_uniform_scores_have_tied_auc(self):
        result = evaluate_probabilities(self.labels, np.full((16, 8), 1 / 8))
        self.assertEqual(result['macro_ovr_auc'], 0.5)
        self.assertEqual(result['accuracy'], 1 / 8)

    def test_permuted_class_columns_are_not_perfect(self):
        result = evaluate_probabilities(self.labels, self.perfect[:, ::-1])
        self.assertEqual(result['accuracy'], 0.0)
        self.assertLess(result['macro_ovr_auc'], 0.5)

    def test_unbalanced_classes_use_macro_not_weighted_auc(self):
        labels = np.array([0, 0, 0, 1, 2])
        scores = np.array([[.8, .1, .1], [.7, .2, .1], [.6, .3, .1],
                           [.2, .7, .1], [.3, .6, .1]])
        result = evaluate_probabilities(labels, scores, num_classes=3)
        # Classes 0 and 1 rank perfectly; class 2 is tied for every sample.
        self.assertAlmostEqual(result['macro_ovr_auc'], (1 + 1 + .5) / 3)

    def test_reject_invalid_probabilities(self):
        for scores in (self.perfect[:, :7], self.perfect * 0,
                       np.full((16, 8), np.nan), np.full((16, 8), -.1)):
            with self.subTest(shape=scores.shape):
                with self.assertRaises(ValueError):
                    evaluate_probabilities(self.labels, scores)

    def test_reject_missing_class(self):
        with self.assertRaises(ValueError):
            evaluate_probabilities(self.labels[self.labels != 7], self.perfect[self.labels != 7])


if __name__ == '__main__':
    unittest.main()
