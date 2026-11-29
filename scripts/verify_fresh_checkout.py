"""Verify committed source in a fresh checkout and Pixi environment; never train."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def record(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def run(args, cwd, env, handle):
    print('+ ' + ' '.join(map(str, args)), flush=True)
    handle.write('+ ' + ' '.join(map(str, args)) + '\n')
    with subprocess.Popen(list(map(str, args)), cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            handle.write(line)
            handle.flush()
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, args)


def clean_environment(root, original):
    env = dict(original)
    for key in list(env):
        if key.startswith(('PIXI_PROJECT_', 'PIXI_ENVIRONMENT_', 'CONDA_')) or key in (
                'PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'JAVA_HOME', 'NXF_JAVA_HOME'):
            env.pop(key, None)
    project_environment = (root / '.pixi').resolve()
    env['PATH'] = os.pathsep.join(entry for entry in env.get('PATH', '').split(os.pathsep)
                                if entry and not Path(entry).resolve().is_relative_to(project_environment))
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-inputs', action='store_true',
                        help='Download a new dataset/checkpoint archive instead of sharing verified local inputs')
    args = parser.parse_args()
    if sys.platform != 'linux':
        raise SystemExit('Run in Ubuntu/WSL from the project checkout.')
    if git(ROOT, 'status', '--porcelain', '--untracked-files=normal'):
        raise SystemExit('Commit project changes first. The fresh check tests exactly the committed HEAD.')
    commit = git(ROOT, 'rev-parse', 'HEAD')
    pixi = shutil.which('pixi')
    if not pixi:
        raise SystemExit('Pixi is not on PATH')
    if not args.download_inputs:
        for name in ['data/raw/bloodmnist.npz', 'data/raw/checkpoints']:
            if not (ROOT / name).exists():
                raise SystemExit(f'Missing cached input: {name}. Prepare inputs first or use --download-inputs.')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder = ROOT / 'results/fresh-check' / stamp
    folder.mkdir(parents=True, exist_ok=False)
    checkout = folder / 'checkout'
    env = clean_environment(ROOT, os.environ)
    state = {'status': 'running', 'source_commit': commit,
             'checkout_method': 'git clone --no-local of committed local repository',
             'input_mode': 'fresh downloads' if args.download_inputs else 'shared raw cache; checksums reverified',
             'separate_pixi_environment': True, 'training_performed': False}
    record(folder / 'verification.json', state)
    try:
        with (folder / 'execution.log').open('w', encoding='utf-8') as log:
            run(['git', 'clone', '--no-local', '--no-checkout', str(ROOT), str(checkout)], ROOT, env, log)
            run(['git', 'checkout', '--detach', commit], checkout, env, log)
            if git(checkout, 'rev-parse', 'HEAD') != commit:
                raise ValueError('Fresh checkout does not match the requested commit')
            if (checkout / '.pixi').exists() or (checkout / 'results/released-evaluation/latest.json').exists():
                raise ValueError('Fresh checkout unexpectedly contains an environment or cached evaluation')
            if not args.download_inputs:
                (checkout / 'data/raw').mkdir(parents=True, exist_ok=True)
                for name in ['bloodmnist.npz', 'checkpoints']:
                    source = ROOT / 'data/raw' / name
                    (checkout / 'data/raw' / name).symlink_to(source, target_is_directory=source.is_dir())
            manifest = str(checkout / 'pixi.toml')
            run([pixi, 'install', '--locked', '--manifest-path', manifest], checkout, env, log)
            run([pixi, 'run', '--locked', '--manifest-path', manifest, 'check-project'], checkout, env, log)
            run([pixi, 'run', '--locked', '--manifest-path', manifest, 'reproduce'], checkout, env, log)
        changed = git(checkout, 'status', '--porcelain', '--untracked-files=normal')
        if changed:
            raise ValueError('Fresh reproduction changed tracked or unignored files:\n' + changed)
        pointer = json.loads((checkout / 'results/released-evaluation/latest.json').read_text())
        summary_path = (checkout / pointer['summary']).resolve()
        if not summary_path.is_relative_to(checkout.resolve()):
            raise ValueError('Evaluation summary is outside the fresh checkout')
        summary = json.loads(summary_path.read_text())
        rendering = json.loads((checkout / 'results/report/render-manifest.json').read_text())
        html = checkout / 'reports/bloodmnist-report.html'
        if sha(html) != rendering['html_sha256']:
            raise ValueError('Fresh report hash mismatch')
        if rendering['results']['training-demo'] is not None:
            raise ValueError('The fresh checkout should not have a pre-existing training demo')
        state.update(status='passed', evaluation_fingerprint=pointer['fingerprint'],
                     mean=summary['mean'], paper_rounding_agreement=summary['matches_published_rounding'],
                     lockfile_sha256=sha(checkout / 'pixi.lock'), report_sha256=sha(html),
                     report_manifest_sha256=sha(checkout / 'results/report/render-manifest.json'),
                     execution_log_sha256=sha(folder / 'execution.log'), clean_worktree=True,
                     report_without_demo=True, checkout=checkout.relative_to(ROOT).as_posix())
        record(folder / 'verification.json', state)
        record(folder.parent / 'latest.json', {'verification': (folder / 'verification.json').relative_to(ROOT).as_posix()})
    except (Exception, KeyboardInterrupt) as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error))
        record(folder / 'verification.json', state)
        raise
    print('PASS: fresh committed checkout reproduced evaluation and rendered a report without demo results.')
    print('Mean accuracy:', summary['mean']['accuracy'])
    print('Mean AUC:', summary['mean']['macro_ovr_auc'])
    print('No training was performed.')
    print('Evidence:', (folder / 'verification.json').relative_to(ROOT))
    print('Report:', html)


if __name__ == '__main__':
    main()
