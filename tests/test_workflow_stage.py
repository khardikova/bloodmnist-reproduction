"""Failure of a stage must preserve logs, stop its commands and leave no success receipt."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import workflow_stage as stage


class WorkflowStageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ['pixi.lock', 'workflow/Snakefile', 'scripts/workflow_stage.py']:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture', encoding='utf-8')
        self.receipt = self.root / 'results/workflow-state/tests.json'

    def test_failure_removes_stale_receipt_and_stops_later_commands(self):
        self.receipt.parent.mkdir(parents=True)
        self.receipt.write_text('{"status": "complete"}')
        commands = [['-c', 'print("failure evidence"); raise SystemExit(7)'],
                    ['-c', 'from pathlib import Path; Path("should-not-exist").touch()']]
        with patch.dict(stage.COMMANDS, {'tests': commands}), patch.object(stage, 'evidence') as evidence:
            with self.assertRaises(stage.subprocess.CalledProcessError) as raised:
                stage.run_stage(self.root, 'tests')
            self.assertEqual(raised.exception.returncode, 7)
            evidence.assert_not_called()
        self.assertFalse(self.receipt.exists())
        self.assertFalse((self.root / 'should-not-exist').exists())
        self.assertIn('failure evidence', (self.root / 'results/workflow-logs/tests.log').read_text())

    def test_success_records_verified_evidence(self):
        with patch.dict(stage.COMMANDS, {'tests': [['-c', 'print("success evidence")']]}), \
                patch.object(stage, 'evidence', return_value={'artifacts': {'fixture': 'verified-hash'}}):
            stage.run_stage(self.root, 'tests')
        record = json.loads(self.receipt.read_text())
        self.assertEqual(record['status'], 'complete')
        self.assertEqual(record['artifacts']['fixture'], 'verified-hash')
        self.assertEqual(record['log_sha256'], stage.sha(self.root / 'results/workflow-logs/tests.log'))

    def test_post_command_validation_failure_leaves_no_receipt(self):
        with patch.dict(stage.COMMANDS, {'tests': [['-c', 'print("command completed")']]}), \
                patch.object(stage, 'evidence', side_effect=ValueError('bad artifact')):
            with self.assertRaisesRegex(ValueError, 'bad artifact'):
                stage.run_stage(self.root, 'tests')
        self.assertFalse(self.receipt.exists())


if __name__ == '__main__':
    unittest.main()
