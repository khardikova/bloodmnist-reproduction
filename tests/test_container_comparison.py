"""Known-answer tests for the host/container comparison, using tiny predictions."""
from pathlib import Path
import copy
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_container_results import compare


class ContainerComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        inputs = {key: 'same' for key in [
            'dataset_sha256', 'model_sha256', 'upstream_commit', 'checkpoints',
            'configuration_sha256', 'study_configuration_sha256',
            'checkpoint_manifest_sha256', 'lockfile_sha256', 'code',
            'python', 'numpy', 'pytorch', 'scikit_learn', 'device',
            'torch_num_threads', 'torch_num_interop_threads']}
        self.records = []
        for name in ['host', 'container']:
            folder = self.root / name
            folder.mkdir()
            for i in (1, 2, 3):
                self.save(folder, i)
            self.records.append({'folder': folder,
                                 'manifest': {'inputs': copy.deepcopy(inputs), 'fingerprint': name},
                                 'summary': {'runs': [{'accuracy': 1.0, 'macro_ovr_auc': 1.0} for _ in range(3)]}})

    def save(self, folder, run, probability_delta=0, wrong_label=False):
        labels = np.arange(8)
        prediction = labels.copy()
        if wrong_label:
            prediction[0] = 1
        scores = np.eye(8, dtype=float)
        scores[0, 0] -= probability_delta
        scores[0, 1] += probability_delta
        np.savez(folder / f'released_run_{run}-predictions.npz', sample_index=labels,
                 y_true=labels, y_pred=prediction, probabilities=scores)

    def invoke(self):
        with patch('compare_container_results.load_result', side_effect=self.records):
            return compare(self.root, self.root)

    def test_identical_predictions_pass(self):
        self.assertEqual(self.invoke()['status'], 'passed')

    def test_small_numeric_difference_passes(self):
        self.save(self.records[1]['folder'], 1, probability_delta=1e-7)
        self.assertEqual(self.invoke()['status'], 'passed')

    def test_large_probability_difference_fails(self):
        self.save(self.records[1]['folder'], 1, probability_delta=1e-3)
        with self.assertRaises(AssertionError):
            self.invoke()

    def test_label_difference_fails(self):
        self.save(self.records[1]['folder'], 2, wrong_label=True)
        with self.assertRaises(AssertionError):
            self.invoke()

    def test_mismatched_lockfile_fails(self):
        self.records[1]['manifest']['inputs']['lockfile_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'lockfile_sha256'):
            self.invoke()

    def test_metric_difference_fails(self):
        self.records[1]['summary']['runs'][2]['macro_ovr_auc'] = 0.99
        with self.assertRaises(AssertionError):
            self.invoke()


if __name__ == '__main__':
    unittest.main()
