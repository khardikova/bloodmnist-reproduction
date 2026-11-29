"""Evaluate all released BloodMNIST 28x28 ResNet-18 checkpoints; never train."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import platform
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def validate_cached(folder, provenance):
    manifest = json.loads((folder / 'manifest.json').read_text())
    if manifest.get('status') != 'complete' or manifest.get('inputs') != provenance:
        raise ValueError('Existing evaluation is incomplete or has different provenance.')
    required = {'summary.json', 'metrics.tsv'}
    for i in (1, 2, 3):
        required.update({f'released_run_{i}-predictions.npz', f'released_run_{i}-confusion.tsv'})
    if not required.issubset(manifest.get('outputs', {})):
        raise ValueError('Existing evaluation is missing required output records.')
    for name, expected in manifest['outputs'].items():
        if Path(name).name != name or not (folder / name).is_file() or digest(folder / name) != expected:
            raise ValueError(f'Existing evaluation output is missing or modified: {name}')
    return json.loads((folder / 'summary.json').read_text())


def show_summary(summary):
    print('\nReleased checkpoint             Accuracy       Macro OvR AUC')
    for row in summary['runs']:
        print(f"{row['run']:30} {row['accuracy']:.6f}       {row['macro_ovr_auc']:.6f}")
    for name, values in [('Mean', summary['mean']), ('Sample SD', summary['sample_sd']),
                         ('Paper (rounded)', summary['published']), ('Mean minus paper', summary['difference_from_paper'])]:
        print(f"{name:30} {values['accuracy']:.6f}       {values['macro_ovr_auc']:.6f}")
    print('Agreement to the paper\'s three decimals:', summary['matches_published_rounding'])
    print('Evaluation of released weights only; no model training or test-based model selection.')


def main():
    import numpy as np
    import sklearn
    import torch
    from evaluation_metrics import evaluate_probabilities

    config_path = ROOT / 'config/reproduction.json'
    config = json.loads(config_path.read_text())
    if config['profile'] != 'released_checkpoint_evaluation' or config['split'] != 'test':
        raise ValueError('Expected the released-checkpoint test evaluation profile')
    if config['dataset'] != 'bloodmnist' or config['image_size'] != 28 or config['num_classes'] != 8:
        raise ValueError('Expected BloodMNIST 28x28 with eight classes')
    if config['train_as_dependency'] or config['select_by_test_metric'] or not config['evaluate_all_released_runs']:
        raise ValueError('All three released runs must be evaluated without training or test selection')
    study = json.loads((ROOT / 'config/study.json').read_text())
    checkpoint_manifest = json.loads((ROOT / 'metadata/checkpoints.json').read_text())
    source = json.loads((ROOT / 'metadata/model-source.json').read_text())
    records = checkpoint_manifest['checkpoints']
    if [item['name'] for item in records] != [f'resnet18_28_{i}.pth' for i in (1, 2, 3)]:
        raise ValueError('Expected exactly the three released 28x28 ResNet-18 checkpoints')
    model_path = ROOT / 'scripts/vendor/medmnist_models.py'
    model_sha = digest(model_path)
    expected = next(item['sha256'] for item in source['files'] if item['path'] == 'scripts/vendor/medmnist_models.py')
    if model_sha != expected:
        raise ValueError('Vendored model hash mismatch')
    raw_path = ROOT / 'data/raw/bloodmnist.npz'
    raw_sha = digest(raw_path)
    if raw_sha != (ROOT / 'metadata/data.sha256').read_text().split()[0]:
        raise ValueError('Dataset hash mismatch')
    for item in records:
        if digest(ROOT / item['path']) != item['sha256']:
            raise ValueError(f"Checkpoint hash mismatch: {item['name']}")
    torch.set_num_threads(config['torch_num_threads'])
    torch.set_num_interop_threads(1)
    provenance = {
        'dataset_sha256': raw_sha, 'model_sha256': model_sha,
        'upstream_commit': source['commit'],
        'checkpoints': {item['name']: item['sha256'] for item in records},
        'configuration_sha256': digest(config_path),
        'study_configuration_sha256': digest(ROOT / 'config/study.json'),
        'checkpoint_manifest_sha256': digest(ROOT / 'metadata/checkpoints.json'),
        'lockfile_sha256': digest(ROOT / 'pixi.lock'),
        'code': {name: digest(ROOT / 'scripts' / name) for name in ['evaluate_checkpoints.py', 'evaluation_metrics.py']},
        'python': platform.python_version(), 'numpy': np.__version__, 'pytorch': str(torch.__version__),
        'scikit_learn': sklearn.__version__, 'platform': platform.platform(),
        'torch_num_threads': torch.get_num_threads(), 'torch_num_interop_threads': torch.get_num_interop_threads(),
        'torch_build_configuration_sha256': hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        'device': 'cpu'
    }
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    output_root = ROOT / 'results/released-evaluation'
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / fingerprint[:20]
    if destination.exists():
        summary = validate_cached(destination, provenance)
        print('Reusing verified evaluation outputs; inputs, code and environment match.', flush=True)
    else:
        with np.load(raw_path, allow_pickle=False) as archive:
            images, labels = archive['test_images'], archive['test_labels']
        if images.shape != (study['split_sizes']['test'], 28, 28, 3) or images.dtype != np.uint8:
            raise ValueError('Unexpected test image shape or dtype')
        if labels.shape != (len(images), 1) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError('Unexpected test labels')
        labels = labels.ravel()
        spec = importlib.util.spec_from_file_location('reference_model', model_path)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        model = reference.ResNet18(in_channels=3, num_classes=8).cpu().eval()
        mean = torch.tensor(config['normalization']['mean'], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(config['normalization']['std'], dtype=torch.float32).view(1, 3, 1, 1)
        batch_size = config['batch_size']
        if batch_size < 1 or (std <= 0).any():
            raise ValueError('Invalid batch size or normalization')
        runs = []
        with tempfile.TemporaryDirectory(prefix='.pending-', dir=output_root) as temporary:
            staging = Path(temporary)
            for number, item in enumerate(records, 1):
                run = f'released_run_{number}'
                loaded = torch.load(ROOT / item['path'], map_location='cpu', weights_only=True)
                if isinstance(loaded, dict) and 'net' in loaded:
                    state = loaded['net']
                elif isinstance(loaded, dict) and 'state_dict' in loaded:
                    state = loaded['state_dict']
                else:
                    state = loaded
                model.load_state_dict(state, strict=True)
                del loaded, state
                scores = np.empty((len(images), 8), dtype=np.float32)
                started = time.perf_counter()
                with torch.inference_mode():
                    for start in range(0, len(images), batch_size):
                        stop = min(start + batch_size, len(images))
                        x = torch.from_numpy(images[start:stop]).permute(0, 3, 1, 2).contiguous().float()
                        x.div_(config['normalization']['uint8_divisor']).sub_(mean).div_(std)
                        scores[start:stop] = torch.softmax(model(x), dim=1).cpu().numpy()
                        batch_number = start // batch_size + 1
                        if batch_number == 1 or batch_number % 5 == 0 or stop == len(images):
                            print(f'{run}: {stop:,}/{len(images):,} test images', flush=True)
                elapsed = time.perf_counter() - started
                metrics = evaluate_probabilities(labels, scores)
                np.savez_compressed(staging / f'{run}-predictions.npz',
                                    sample_index=np.arange(len(images)), y_true=labels,
                                    y_pred=scores.argmax(axis=1), probabilities=scores)
                with (staging / f'{run}-confusion.tsv').open('w', newline='', encoding='utf-8') as handle:
                    writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
                    writer.writerow(['true_class / predicted_class', *study['labels']])
                    for name, row in zip(study['labels'], metrics['confusion_matrix']):
                        writer.writerow([name, *row])
                runs.append({'run': run, 'checkpoint': item['name'], 'checkpoint_sha256': item['sha256'],
                             'inference_seconds': elapsed, **metrics})
                print(f"{run}: accuracy={metrics['accuracy']:.6f}; AUC={metrics['macro_ovr_auc']:.6f}; inference={elapsed:.1f}s", flush=True)
            keys = ['accuracy', 'macro_ovr_auc']
            averages = {key: float(np.mean([row[key] for row in runs])) for key in keys}
            deviations = {key: float(np.std([row[key] for row in runs], ddof=1)) for key in keys}
            published = config['published_reference']['metrics']
            summary = {'scope': 'released_checkpoint_evaluation', 'training_performed': False,
                       'split': 'test', 'class_names': study['labels'], 'runs': runs,
                       'mean': averages, 'sample_sd': deviations, 'published': published,
                       'published_reference': config['published_reference'],
                       'difference_from_paper': {key: averages[key] - published[key] for key in keys},
                       'matches_published_rounding': {key: f'{averages[key]:.3f}' == f'{published[key]:.3f}' for key in keys},
                       'interpretation': 'Mean of individual checkpoint metrics, not an ensemble. SD describes released runs; run identifiers are not known seeds. Published values are rounded. Agreement is descriptive, not a test requiring a pass.'}
            write_json(staging / 'summary.json', summary)
            with (staging / 'metrics.tsv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
                writer.writerow(['result', *keys])
                for row in runs:
                    writer.writerow([row['run'], *[f'{row[key]:.9f}' for key in keys]])
                for name, values in [('mean', averages), ('sample_sd', deviations), ('paper', published), ('mean_minus_paper', summary['difference_from_paper'])]:
                    writer.writerow([name, *[f'{values[key]:.9f}' for key in keys]])
            outputs = {path.name: digest(path) for path in staging.iterdir() if path.is_file()}
            write_json(staging / 'manifest.json', {'status': 'complete', 'fingerprint': fingerprint,
                                                   'inputs': provenance, 'outputs': outputs})
            staging.rename(destination)
    latest = {'run_directory': destination.relative_to(ROOT).as_posix(), 'fingerprint': fingerprint,
              'summary': (destination / 'summary.json').relative_to(ROOT).as_posix(),
              'metrics': (destination / 'metrics.tsv').relative_to(ROOT).as_posix()}
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=output_root, delete=False, suffix='.tmp') as handle:
        json.dump(latest, handle, indent=2)
        handle.write('\n')
        temporary_pointer = Path(handle.name)
    temporary_pointer.replace(output_root / 'latest.json')
    show_summary(summary)
    print('Results:', destination.relative_to(ROOT))
    print('Latest result pointer: results/released-evaluation/latest.json')


if __name__ == '__main__':
    main()
