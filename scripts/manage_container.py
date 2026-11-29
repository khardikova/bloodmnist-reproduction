"""Pin, build and verify the BloodMNIST image from Ubuntu/WSL."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TAG = 'bloodmnist-reproduction:0.1.0'
BASE_TAG = 'ghcr.io/prefix-dev/pixi:0.84.2'
PIN = ROOT / 'containers/base-image.txt'
BUILD = ROOT / 'results/container-build.json'


def run(args, capture=False):
    print('+ ' + ' '.join(map(str, args)), flush=True)
    result = subprocess.run(list(map(str, args)), cwd=ROOT, check=True,
                            text=True, stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_pin():
    value = PIN.read_text(encoding='utf-8').strip()
    if not re.fullmatch(r'ghcr\.io/prefix-dev/pixi@sha256:[a-f0-9]{64}', value):
        raise ValueError('Expected a digest-pinned official Pixi image in containers/base-image.txt')
    return value


def pin():
    if PIN.exists():
        print('Reusing pinned base:', read_pin())
        return
    run(['docker', 'pull', '--platform', 'linux/amd64', BASE_TAG])
    digests = json.loads(run(['docker', 'image', 'inspect', BASE_TAG,
                             '--format', '{{json .RepoDigests}}'], capture=True))
    selected = next(item for item in digests if item.startswith('ghcr.io/prefix-dev/pixi@sha256:'))
    version = run(['docker', 'run', '--rm', '--platform', 'linux/amd64', '--network', 'none',
                   '--entrypoint', 'pixi', selected, '--version'], capture=True)
    if version != 'pixi 0.84.2':
        raise ValueError(f'Unexpected base-image Pixi version: {version}')
    PIN.write_text(selected + '\n', encoding='utf-8')
    print('Pinned base image:', selected)


def source_hashes():
    paths = [ROOT / name for name in ['pixi.toml', 'pixi.lock', '.dockerignore', '_quarto.yml', 'README.md', 'LICENSE', 'CITATION.cff', 'THIRD_PARTY_NOTICES.md', 'CONTRIBUTING.md', 'CODE_OF_CONDUCT.md']]
    paths.extend(ROOT / 'containers' / name for name in ['Dockerfile', 'entrypoint.sh', 'base-image.txt'])
    for folder in ['scripts', 'config', 'metadata', 'tests', 'docs', 'workflow']:
        paths.extend(p for p in (ROOT / folder).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.pyo'))
    paths.extend((ROOT / 'reports').glob('*.qmd'))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(paths))}


def build():
    base = read_pin()
    before = source_hashes()
    run(['docker', 'build', '--platform', 'linux/amd64', '--build-arg', f'PIXI_BASE={base}',
         '--file', 'containers/Dockerfile', '--tag', TAG, '.'])
    image_id = run(['docker', 'image', 'inspect', TAG, '--format', '{{.Id}}'], capture=True)
    if source_hashes() != before:
        raise RuntimeError('Build inputs changed during the build. Rebuild before verification.')
    write_json(BUILD, {'image': TAG, 'image_id': image_id, 'base': base,
                       'platform': 'linux/amd64', 'source_sha256': before})
    print('Built:', image_id)
    print('Build provenance: results/container-build.json')


def check():
    from compare_container_results import compare
    record = json.loads(BUILD.read_text(encoding='utf-8'))
    if record['source_sha256'] != source_hashes():
        raise ValueError('Code, configuration or environment changed since building. Run container-build again.')
    image_id = record['image_id']
    run(['docker', 'image', 'inspect', image_id], capture=True)
    # Direct script invocation avoids download and training task dependencies.
    run([sys.executable, 'scripts/evaluate_checkpoints.py'])
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / 'results/container-validation' / stamp
    output = destination / 'results'
    output.mkdir(parents=True)
    if ',' in str(ROOT):
        raise ValueError('This helper requires a project path without commas for Docker bind mounts')
    run(['docker', 'run', '--rm', '--platform', 'linux/amd64', '--network', 'none',
         '--user', f'{os.getuid()}:{os.getgid()}',
         '--mount', f'type=bind,source={ROOT / "data/raw"},target=/app/data/raw,readonly',
         '--mount', f'type=bind,source={output},target=/app/results',
         image_id, 'python', 'scripts/evaluate_checkpoints.py'])
    if source_hashes() != record['source_sha256']:
        raise RuntimeError('Project inputs changed during validation; rebuild and repeat.')
    result = compare(ROOT, destination)
    result.update(image_id=image_id, base_image=record['base'],
                  source_sha256=record['source_sha256'],
                  container_root=destination.relative_to(ROOT).as_posix())
    write_json(destination / 'comparison.json', result)
    write_json(ROOT / 'results/container-validation/latest.json',
               {'comparison': (destination / 'comparison.json').relative_to(ROOT).as_posix()})
    print('PASS: all three released checkpoints agree between host and container.')
    print('No training was performed.')
    print('Comparison:', (destination / 'comparison.json').relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['pin', 'build', 'check'])
    args = parser.parse_args()
    if sys.platform != 'linux':
        raise SystemExit('Run this helper from Ubuntu/WSL, inside the project Pixi environment.')
    run(['docker', 'info'], capture=True)
    {'pin': pin, 'build': build, 'check': check}[args.action]()


if __name__ == '__main__':
    main()
