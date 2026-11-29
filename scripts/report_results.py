"""Read verified historical results for reporting; never evaluate or train models."""
from pathlib import Path
import hashlib
import json


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            value.update(block)
    return value.hexdigest()


def load_result(root, kind, optional=False):
    root = Path(root).resolve()
    base = root / 'results' / kind
    pointer_path = base / 'latest.json'
    if optional and not pointer_path.exists():
        return None
    if not pointer_path.is_file():
        raise FileNotFoundError(f'Missing {pointer_path}. Complete the evaluation before rendering.')
    pointer = json.loads(pointer_path.read_text(encoding='utf-8'))
    folder = (root / pointer['run_directory']).resolve()
    if folder.parent != base.resolve():
        raise ValueError('Result pointer must identify a run inside its own results directory')
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    fingerprint = hashlib.sha256(json.dumps(manifest['inputs'], sort_keys=True).encode()).hexdigest()
    if (manifest.get('status') != 'complete' or manifest.get('fingerprint') != fingerprint
            or pointer.get('fingerprint') != fingerprint or folder.name != fingerprint[:20]):
        raise ValueError('Result is incomplete or its provenance fingerprint is inconsistent')
    if (root / pointer['summary']).resolve() != folder / 'summary.json':
        raise ValueError('Summary pointer does not match the run directory')
    required = {'summary.json'}
    if kind == 'released-evaluation':
        required.add('metrics.tsv')
        for i in (1, 2, 3):
            required.update({f'released_run_{i}-confusion.tsv', f'released_run_{i}-predictions.npz'})
    elif kind == 'training-demo':
        required.update({'learning-curve.tsv', 'best_model.pth', 'test-confusion.tsv', 'test-predictions.npz'})
    else:
        raise ValueError('Unsupported report result type')
    if not required.issubset(manifest.get('outputs', {})):
        raise ValueError('Result manifest is missing required output records')
    for name, expected in manifest['outputs'].items():
        path = folder / name
        if (Path(name).name != name or path.resolve().parent != folder or
                not path.is_file() or digest(path) != expected):
            raise ValueError(f'Missing or modified result: {name}')
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    if kind == 'released-evaluation':
        if (summary.get('scope') != 'released_checkpoint_evaluation' or
                summary.get('training_performed') is not False or summary.get('split') != 'test' or
                [row['run'] for row in summary['runs']] != [f'released_run_{i}' for i in (1, 2, 3)]):
            raise ValueError('Expected test evaluation of all three released checkpoints')
    else:
        if (summary.get('profile') != 'demo' or summary.get('epochs_completed') != 5 or
                summary.get('full_retraining_performed') is not False or
                summary.get('test_metrics') is None):
            raise ValueError('Expected a completed five-epoch demo, not a smoke test')
    return {'folder': folder, 'manifest': manifest, 'summary': summary,
            'pointer_sha256': digest(pointer_path), 'manifest_sha256': digest(folder / 'manifest.json')}


def markdown_table(headers, rows):
    def escape(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['| ' + ' | '.join(map(escape, headers)) + ' |',
             '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(map(escape, row)) + ' |' for row in rows)
    return '\n'.join(lines)
