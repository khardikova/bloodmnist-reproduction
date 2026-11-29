"""Reporting must reject altered or incomplete outputs and allow historical runs."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from report_results import digest, load_result


class ReportResultsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def fixture(self, kind='released-evaluation', profile='demo'):
        inputs = {'lockfile_sha256': 'historical-lock', 'profile': profile}
        fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        folder = self.root / 'results' / kind / fingerprint[:20]
        folder.mkdir(parents=True)
        if kind == 'released-evaluation':
            summary = {'scope': 'released_checkpoint_evaluation', 'training_performed': False,
                       'split': 'test', 'runs': [{'run': f'released_run_{i}'} for i in (1, 2, 3)]}
            files = ['metrics.tsv'] + [f'released_run_{i}-{suffix}' for i in (1, 2, 3)
                                      for suffix in ['confusion.tsv', 'predictions.npz']]
        else:
            summary = {'profile': profile, 'epochs_completed': 5,
                       'full_retraining_performed': False, 'test_metrics': {}}
            files = ['learning-curve.tsv', 'best_model.pth', 'test-confusion.tsv', 'test-predictions.npz']
        for name in files:
            (folder / name).write_bytes(b'test fixture, not scientific data')
        (folder / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
        manifest = {'status': 'complete', 'inputs': inputs, 'fingerprint': fingerprint,
                    'outputs': {path.name: digest(path) for path in folder.iterdir()}}
        (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        pointer = {'run_directory': folder.relative_to(self.root).as_posix(),
                   'summary': (folder / 'summary.json').relative_to(self.root).as_posix(),
                   'fingerprint': fingerprint}
        (folder.parent / 'latest.json').write_text(json.dumps(pointer), encoding='utf-8')
        return folder

    def test_historical_results_survive_new_reporting_lockfile(self):
        self.fixture()
        (self.root / 'pixi.lock').write_text('new reporting environment')
        result = load_result(self.root, 'released-evaluation')
        self.assertEqual(result['manifest']['inputs']['lockfile_sha256'], 'historical-lock')

    def test_changed_output_rejected(self):
        folder = self.fixture()
        (folder / 'metrics.tsv').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'modified result'):
            load_result(self.root, 'released-evaluation')

    def test_missing_required_output_record_rejected(self):
        folder = self.fixture()
        path = folder / 'manifest.json'
        manifest = json.loads(path.read_text())
        del manifest['outputs']['metrics.tsv']
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'missing required'):
            load_result(self.root, 'released-evaluation')

    def test_missing_optional_demo_is_allowed(self):
        self.assertIsNone(load_result(self.root, 'training-demo', optional=True))
        with self.assertRaises(FileNotFoundError):
            load_result(self.root, 'released-evaluation')

    def test_smoke_cannot_be_reported_as_demo(self):
        self.fixture('training-demo', 'smoke')
        with self.assertRaisesRegex(ValueError, 'not a smoke test'):
            load_result(self.root, 'training-demo')

    def test_valid_demo_is_loaded(self):
        self.fixture('training-demo')
        self.assertEqual(load_result(self.root, 'training-demo')['summary']['profile'], 'demo')

    def test_incomplete_or_inconsistent_manifest_rejected(self):
        folder = self.fixture()
        path = folder / 'manifest.json'
        original = path.read_text()
        for key, value in [('status', 'pending'), ('fingerprint', 'wrong')]:
            manifest = json.loads(original)
            manifest[key] = value
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'provenance fingerprint'):
                load_result(self.root, 'released-evaluation')

    def test_pointer_cannot_escape_its_result_directory(self):
        folder = self.fixture()
        path = folder.parent / 'latest.json'
        pointer = json.loads(path.read_text())
        pointer['run_directory'] = 'results/another-experiment/run'
        path.write_text(json.dumps(pointer))
        with self.assertRaisesRegex(ValueError, 'inside its own'):
            load_result(self.root, 'released-evaluation')


if __name__ == '__main__':
    unittest.main()
