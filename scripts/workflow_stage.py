"""Run one verified workflow stage and write a success receipt only after completion."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {
    'data': [['scripts/download_data.py'], ['scripts/inspect_data.py']],
    'checkpoints': [['scripts/download_checkpoints.py'], ['scripts/check_checkpoints.py']],
    'tests': [['-m', 'unittest', 'discover', '-s', 'tests', '-p', pattern, '-v']
              for pattern in ['test_evaluation_metrics.py', 'test_report_results.py']],
    'evaluate': [['scripts/evaluate_checkpoints.py']],
    'report': [['scripts/render_report.py']],
}


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def evidence(root, stage):
    paths = []
    extra = {}
    if stage == 'data':
        paths = ['data/raw/bloodmnist.npz', 'metadata/data.sha256', 'results/data-summary.tsv']
    elif stage == 'checkpoints':
        metadata = json.loads((root / 'metadata/checkpoints.json').read_text(encoding='utf-8'))
        paths = ['metadata/checkpoints.json', 'metadata/checkpoints.sha256',
                 'results/checkpoint-validation.json'] + [item['path'] for item in metadata['checkpoints']]
    elif stage == 'tests':
        paths = ['tests/test_evaluation_metrics.py', 'tests/test_report_results.py']
    elif stage == 'evaluate':
        from report_results import load_result
        result = load_result(root, 'released-evaluation')
        paths = ['results/released-evaluation/latest.json',
                 (result['folder'] / 'manifest.json').relative_to(root).as_posix()]
        extra = {'run_fingerprint': result['manifest']['fingerprint'],
                 'result_directory': result['folder'].relative_to(root).as_posix()}
    elif stage == 'report':
        paths = ['reports/bloodmnist-report.html', 'results/report/render-manifest.json']
        manifest = json.loads((root / paths[1]).read_text(encoding='utf-8'))
        if manifest['html_sha256'] != sha(root / paths[0]):
            raise ValueError('Rendered HTML differs from its provenance record')
        extra = {'included_results': manifest['results']}
    return {'artifacts': {name: sha(root / name) for name in paths}, **extra}


def run_stage(root, stage, engine="snakemake"):
    root = Path(root).resolve()
    receipt = root / 'results/workflow-state' / f'{stage}.json'
    log = root / 'results/workflow-logs' / f'{stage}.log'
    receipt.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    # A failed repeat must not leave an old success receipt for this stage.
    receipt.unlink(missing_ok=True)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with log.open('w', encoding='utf-8') as handle:
        for arguments in COMMANDS[stage]:
            command = [sys.executable, *arguments]
            line = '+ ' + ' '.join(command) + '\n'
            print(line, end='', flush=True)
            handle.write(line)
            handle.flush()
            with subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as child:
                for line in child.stdout:
                    print(line, end='', flush=True)
                    handle.write(line)
                    handle.flush()
                returncode = child.wait()
            if returncode:
                raise subprocess.CalledProcessError(returncode, command)
    checked = evidence(root, stage)
    payload = {'stage': stage, 'status': 'complete', 'started_utc': started,
               'completed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'commands': COMMANDS[stage], 'python': sys.executable,
               'lockfile_sha256': sha(root / 'pixi.lock'),
               'workflow_engine': engine,
               'workflow_source_sha256': {
                   name: sha(root / name) for name in (
                       ['workflow/Snakefile'] if engine == 'snakemake' else
                       ['workflow/nextflow/main.nf', 'workflow/nextflow/nextflow.config'])},
               'stage_script_sha256': sha(root / 'scripts/workflow_stage.py'),
               'log_sha256': sha(log), **checked}
    temporary = receipt.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    temporary.replace(receipt)
    print(f'Completed stage: {stage}; receipt: {receipt.relative_to(root)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=COMMANDS)
    parser.add_argument('--engine', choices=['snakemake', 'nextflow'], default='snakemake')
    args = parser.parse_args()
    run_stage(ROOT, args.stage, args.engine)


if __name__ == '__main__':
    main()
