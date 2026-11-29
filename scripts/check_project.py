"""Check project metadata, vendored hashes and Git exclusions without downloading data."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            value.update(block)
    return value.hexdigest()


def check(root):
    required = ['README.md', 'LICENSE', 'CITATION.cff', 'THIRD_PARTY_NOTICES.md',
                'CONTRIBUTING.md', 'CODE_OF_CONDUCT.md', 'docs/structure.md',
                'docs/sources.md', 'docs/reproduction.md', 'docs/release-checklist.md',
                'pixi.toml', 'pixi.lock', 'workflow/Snakefile',
                'workflow/nextflow/main.nf', 'workflow/nextflow/nextflow.config',
                'scripts/vendor/MedMNIST-LICENSE.txt',
                'scripts/vendor/pytorch-cifar-LICENSE.txt',
                'containers/validation-0.1.0.json', 'docs/workflow-comparison.json']
    for name in required:
        if not (root / name).is_file():
            raise ValueError(f'Missing project file: {name}')
    # JSON is valid YAML syntax; keep basic checks dependency-free.
    citation = json.loads((root / 'CITATION.cff').read_text(encoding='utf-8'))
    if citation.get('cff-version') != '1.2.0' or citation.get('type') != 'software':
        raise ValueError('Unexpected citation format or type')
    if citation.get('license') != 'MIT' or not citation.get('title') or not citation.get('message'):
        raise ValueError('Missing citation fields or wrong project license')
    if citation.get('authors') != [{'given-names': 'Daria', 'family-names': 'Khardikova'}]:
        raise ValueError('Review the project author in CITATION.cff')
    if citation.get('repository-code') != 'https://github.com/khardikova/bloodmnist-reproduction':
        raise ValueError('Unexpected citation repository')
    license_text = (root / 'LICENSE').read_text(encoding='utf-8')
    if 'MIT License' not in license_text or 'Copyright (c) 2026 Daria Khardikova' not in license_text:
        raise ValueError('Review the project license and copyright attribution')
    upstream = json.loads((root / 'metadata/model-source.json').read_text(encoding='utf-8'))
    for item in upstream['files']:
        if digest(root / item['path']) != item['sha256']:
            raise ValueError(f'Vendored file changed: {item["path"]}')
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0')
    for name in filter(None, tracked):
        if name.endswith('/.gitkeep'):
            continue
        if (name.startswith(('.pixi/', 'data/raw/', 'data/processed/', 'results/', '.nextflow/', '.snakemake/', '.quarto/'))
                or name.endswith(('.pth', '.pt', '.npz', '.quarto_ipynb', '.tar', '.tar.gz'))):
            raise ValueError(f'Generated data/environment artifact is tracked by Git: {name}')
    print('OK: required project files, basic citation fields, source hashes and Git exclusions checked.')
    print('Citation check covers project fields; it is not a full CFF schema validation.')
    print('No downloads, inference or training were performed.')


if __name__ == '__main__':
    check(ROOT)
