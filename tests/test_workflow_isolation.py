"""Verify that workflow comparison workspaces cannot reuse the original evaluation."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_workflows import prepare_workspace


class WorkflowIsolationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'source'
        self.root.mkdir()
        for name in ['pixi.toml', 'pixi.lock', '_quarto.yml', 'scripts/model.py',
                     'metadata/data.sha256', 'config/study.json', 'workflow/Snakefile',
                     'workflow/nextflow/main.nf', 'reports/report.qmd', 'tests/test_example.py']:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('source fixture', encoding='utf-8')
        for name in ['data/raw/example.npz', 'results/released-evaluation/latest.json',
                     '.pixi/envs/default/example', 'reports/report.html',
                     'scripts/__pycache__/model.pyc']:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('must not be copied', encoding='utf-8')

    @unittest.skipIf(sys.platform == 'win32', 'Directory symlinks require Windows privileges; run in Ubuntu/CI')
    def test_sources_are_isolated_while_data_are_shared(self):
        destination = self.root / 'results/comparison/project'
        with patch('report_results.load_result', return_value=None):
            hashes = prepare_workspace(self.root, destination)
        self.assertIn('scripts/model.py', hashes)
        self.assertFalse((destination / 'results/released-evaluation').exists())
        self.assertFalse((destination / '.pixi').exists())
        self.assertFalse((destination / 'reports/report.html').exists())
        self.assertFalse((destination / 'scripts/__pycache__').exists())
        self.assertTrue((destination / 'data/raw').is_symlink())
        self.assertEqual((destination / 'data/raw').resolve(), (self.root / 'data/raw').resolve())
        (destination / 'scripts/model.py').write_text('changed copy')
        self.assertEqual((self.root / 'scripts/model.py').read_text(), 'source fixture')

    def test_existing_workspace_is_never_reused(self):
        destination = self.root / 'results/existing'
        destination.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            prepare_workspace(self.root, destination)

    @unittest.skipIf(sys.platform == 'win32', 'Directory symlinks require Windows privileges; run in Ubuntu/CI')
    def test_invalid_existing_demo_stops_preparation(self):
        destination = self.root / 'results/invalid-demo/project'
        with patch('report_results.load_result', side_effect=ValueError('altered demo')):
            with self.assertRaisesRegex(ValueError, 'altered demo'):
                prepare_workspace(self.root, destination)


if __name__ == '__main__':
    unittest.main()
