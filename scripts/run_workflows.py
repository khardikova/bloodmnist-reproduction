"""Run local workflow engines in separate workspaces and compare fresh evaluations."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def source_paths(root):
    paths = [root / name for name in ['pixi.toml', 'pixi.lock', '_quarto.yml']]
    for directory in ['scripts', 'config', 'metadata', 'tests', 'workflow']:
        paths.extend(path for path in (root / directory).rglob('*') if path.is_file()
                     and '__pycache__' not in path.parts and path.suffix not in ('.pyc', '.pyo'))
    paths.extend((root / 'reports').glob('*.qmd'))
    paths.extend((root / 'reports').glob('*.bib'))
    return sorted(set(paths))


def prepare_workspace(root, destination):
    """Copy sources and optional completed demo; never copy cached released evaluation."""
    from report_results import load_result
    root, destination = Path(root).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for path in source_paths(root):
        relative = path.relative_to(root)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha(target)
        if sha(path) != hashes[relative.as_posix()]:
            raise RuntimeError(f'Source changed while copying: {relative}')
    raw = root / 'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    (destination / 'data').mkdir()
    (destination / 'data/raw').symlink_to(raw, target_is_directory=True)
    # The report expects normal project-relative paths. Copy only completed
    # demo artifacts (about 43 MB), excluding large optimizer/resume checkpoints.
    demo = load_result(root, 'training-demo', optional=True)
    if demo is not None:
        target_base = destination / 'results/training-demo'
        target_run = target_base / demo['folder'].name
        target_run.mkdir(parents=True)
        for name in [*demo['manifest']['outputs'], 'manifest.json']:
            shutil.copy2(demo['folder'] / name, target_run / name)
        shutil.copy2(root / 'results/training-demo/latest.json', target_base / 'latest.json')
        load_result(destination, 'training-demo')
    return hashes


def run(command, cwd, log, env):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w', encoding='utf-8') as handle:
        line = '+ ' + shlex.join(list(map(str, command))) + '\n'
        print(line, end='', flush=True)
        handle.write(line)
        with subprocess.Popen(list(map(str, command)), cwd=cwd, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as child:
            for line in child.stdout:
                print(line, end='', flush=True)
                handle.write(line)
                handle.flush()
            code = child.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)


def execute_engine(root, attempt, engine, env):
    from report_results import load_result
    folder = attempt / engine
    project = folder / 'project'
    sources = prepare_workspace(root, project)
    log = folder / 'execution.log'
    if engine == 'snakemake':
        command = ['snakemake', '--snakefile', str(project / 'workflow/Snakefile'),
                   '--directory', str(project), '--cores', '2', '--forceall', '--rerun-incomplete']
    else:
        parameters = folder / 'params.json'
        write_json(parameters, {'root_shell': shlex.quote(str(project)),
                                'python_shell': shlex.quote(sys.executable)})
        command = ['nextflow', '-C', str(project / 'workflow/nextflow/nextflow.config'),
                   'run', str(project / 'workflow/nextflow/main.nf'),
                   '-params-file', str(parameters), '-work-dir', str(folder / 'work'),
                   '-ansi-log', 'false', '-with-trace', str(folder / 'trace.tsv'),
                   '-with-report', str(folder / 'execution-report.html')]
    run(command, folder, log, env)
    for relative, expected in sources.items():
        if sha(root / relative) != expected or sha(project / relative) != expected:
            raise RuntimeError(f'Source changed during execution: {relative}')
    result = load_result(project, 'released-evaluation')
    rendering = json.loads((project / 'results/report/render-manifest.json').read_text(encoding='utf-8'))
    if rendering['html_sha256'] != sha(project / 'reports/bloodmnist-report.html'):
        raise ValueError('Rendered report checksum mismatch')
    if rendering['results']['released-evaluation']['fingerprint'] != result['manifest']['fingerprint']:
        raise ValueError('Report does not describe this workflow evaluation')
    receipts = {}
    for name in ['data', 'checkpoints', 'tests', 'evaluate', 'report']:
        path = project / 'results/workflow-state' / f'{name}.json'
        receipt = json.loads(path.read_text(encoding='utf-8'))
        if receipt.get('status') != 'complete' or receipt.get('workflow_engine') != engine:
            raise ValueError(f'Wrong engine or incomplete stage receipt: {name}')
        receipts[name] = sha(path)
    write_json(folder / 'run.json', {'engine': engine, 'status': 'complete',
               'project': project.relative_to(root).as_posix(), 'source_sha256': sources,
               'receipt_sha256': receipts, 'execution_log_sha256': sha(log),
               'evaluation_fingerprint': result['manifest']['fingerprint'],
               'report_manifest_sha256': sha(project / 'results/report/render-manifest.json'),
               'mean': result['summary']['mean']})
    print(f'{engine}: mean accuracy={result["summary"]["mean"]["accuracy"]:.6f}; '
          f'AUC={result["summary"]["mean"]["macro_ovr_auc"]:.6f}', flush=True)
    print('Report:', project / 'reports/bloodmnist-report.html', flush=True)
    return project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['nextflow', 'compare'])
    args = parser.parse_args()
    if sys.platform != 'linux':
        raise SystemExit('Run in the project Pixi environment in Ubuntu/WSL.')
    env = os.environ.copy()
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', '')
    env.setdefault('NXF_OPTS', '-Xms128m -Xmx512m')
    tools = ['nextflow'] + (['snakemake'] if args.mode == 'compare' else [])
    for tool in tools:
        if not shutil.which(tool, path=env['PATH']):
            raise SystemExit(f'{tool} is missing from the active environment')
    base = ROOT / 'results' / ('workflow-comparison' if args.mode == 'compare' else 'nextflow-runs')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    attempt = base / stamp
    attempt.mkdir(parents=True, exist_ok=False)
    write_json(attempt / 'attempt.json', {'status': 'running', 'mode': args.mode})
    try:
        if args.mode == 'compare':
            host = execute_engine(ROOT, attempt, 'snakemake', env)
            other = execute_engine(ROOT, attempt, 'nextflow', env)
            records = [json.loads((attempt / engine / 'run.json').read_text(encoding='utf-8'))
                       for engine in ['snakemake', 'nextflow']]
            if records[0]['source_sha256'] != records[1]['source_sha256']:
                raise ValueError('Project sources differ between the two workflow workspaces')
            from compare_container_results import compare
            comparison = compare(host, other)
            comparison['snakemake_fingerprint'] = comparison.pop('host_fingerprint')
            comparison['nextflow_fingerprint'] = comparison.pop('container_fingerprint')
            comparison.update(scope='fresh workflow inference comparison on this machine',
                              snakemake_project=host.relative_to(ROOT).as_posix(),
                              nextflow_project=other.relative_to(ROOT).as_posix(),
                              run_records={engine: sha(attempt / engine / 'run.json')
                                           for engine in ['snakemake', 'nextflow']})
            write_json(attempt / 'comparison.json', comparison)
            print('PASS: Snakemake and Nextflow predictions and metrics agree for all three checkpoints.')
        else:
            execute_engine(ROOT, attempt, 'nextflow', env)
            print('PASS: Nextflow completed verification, evaluation and reporting.')
        write_json(attempt / 'attempt.json', {'status': 'complete', 'mode': args.mode})
        write_json(base / 'latest.json', {'attempt_directory': attempt.relative_to(ROOT).as_posix()})
    except (Exception, KeyboardInterrupt) as error:
        write_json(attempt / 'attempt.json', {'status': 'failed', 'mode': args.mode,
                   'error_type': type(error).__name__, 'error': str(error)})
        raise
    print('No training was performed.')
    print('Results:', attempt.relative_to(ROOT))


if __name__ == '__main__':
    main()
