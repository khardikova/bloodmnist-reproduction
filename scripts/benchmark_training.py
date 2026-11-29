"""Bounded CPU timing experiment. Saves timing only, never a trained checkpoint."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def estimate_seconds(train_seconds, eval_seconds, split_sizes, batch_size, epochs):
    train_batches = math.ceil(split_sizes['train'] / batch_size)
    val_batches = math.ceil(split_sizes['val'] / batch_size)
    test_batches = math.ceil(split_sizes['test'] / batch_size)
    return epochs * (train_batches * train_seconds + val_batches * eval_seconds) + test_batches * eval_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=5, help='Measured training batches, after one warm-up')
    parser.add_argument('--eval-steps', type=int, default=3, help='Measured validation batches, after one warm-up')
    parser.add_argument('--max-seconds', type=float, default=120, help='Soft timing budget, checked between batches')
    args = parser.parse_args()
    if not 2 <= args.steps <= 20 or not 2 <= args.eval_steps <= 10 or args.max_seconds <= 0:
        parser.error('Use 2-20 training steps, 2-10 evaluation steps and a positive time budget.')
    if not sys.platform.startswith('linux'):
        raise SystemExit('Run this benchmark in Ubuntu/WSL; memory measurement uses Linux units.')

    import resource
    import numpy as np
    import torch

    config_path = ROOT / 'config/training.json'
    config = json.loads(config_path.read_text())
    study = json.loads((ROOT / 'config/study.json').read_text())
    source = json.loads((ROOT / 'metadata/model-source.json').read_text())
    if source['commit'] != '70b6b3a7ad7afddff1df2a3b735235830fbdb142':
        raise ValueError('Unexpected model revision')
    model_path = ROOT / 'scripts/vendor/medmnist_models.py'
    expected_model = next(item['sha256'] for item in source['files'] if item['path'] == 'scripts/vendor/medmnist_models.py')
    if digest(model_path) != expected_model:
        raise ValueError('Vendored model does not match its recorded hash')
    if config['device'] != 'cpu' or config['model'] != 'medmnist_small_image_resnet18':
        raise ValueError('This timing test is for the CPU small-image ResNet-18 configuration')
    if config['image_size'] != 28 or config['in_channels'] != 3 or config['num_classes'] != 8:
        raise ValueError('Expected BloodMNIST 28x28 RGB with eight classes')

    torch.set_num_threads(config['torch_num_threads'])
    torch.set_num_interop_threads(1)
    seed = config['seeds'][0]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    raw_path = ROOT / 'data/raw/bloodmnist.npz'
    raw_sha = digest(raw_path)
    if raw_sha != (ROOT / 'metadata/data.sha256').read_text().split()[0]:
        raise ValueError('Dataset checksum mismatch')
    # Load only train and validation arrays. No test images or labels are accessed.
    arrays = {}
    with np.load(raw_path, allow_pickle=False) as archive:
        for split in ('train', 'val'):
            x, y = archive[f'{split}_images'], archive[f'{split}_labels']
            if x.shape != (study['split_sizes'][split], 28, 28, 3) or x.dtype != np.uint8:
                raise ValueError(f'Unexpected {split} images')
            if y.shape != (len(x), 1) or not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() >= 8:
                raise ValueError(f'Unexpected {split} labels')
            arrays[split] = (x, y.ravel())

    spec = importlib.util.spec_from_file_location('reference_model', model_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.ResNet18(in_channels=3, num_classes=8).cpu()
    optimizer_config = config['optimizer']
    if optimizer_config['name'] != 'Adam' or config['loss'] != 'cross_entropy':
        raise ValueError('Expected Adam and cross entropy for this timing test')
    optimizer = torch.optim.Adam(model.parameters(), lr=optimizer_config['lr'],
                                 betas=tuple(optimizer_config['betas']), eps=optimizer_config['eps'],
                                 weight_decay=optimizer_config['weight_decay'], amsgrad=optimizer_config['amsgrad'])
    loss_fn = torch.nn.CrossEntropyLoss()
    mean = torch.tensor(config['normalization']['mean']).view(1, 3, 1, 1)
    std = torch.tensor(config['normalization']['std']).view(1, 3, 1, 1)
    batch_size = config['batch_size']
    orders = {split: rng.permutation(len(arrays[split][0])) for split in arrays}

    def batch(split, index):
        positions = (np.arange(batch_size) + index * batch_size) % len(orders[split])
        selected = orders[split][positions]
        x, y = arrays[split]
        inputs = torch.from_numpy(x[selected]).permute(0, 3, 1, 2).contiguous().float()
        inputs.div_(config['normalization']['uint8_divisor']).sub_(mean).div_(std)
        return inputs, torch.from_numpy(y[selected].astype(np.int64))

    first_weights = model.conv1.weight.detach().clone()
    print(f'CPU timing only: batch={batch_size}, threads={torch.get_num_threads()}, parameters={sum(p.numel() for p in model.parameters()):,}', flush=True)
    print('One warm-up per phase, then up to 5 training and 3 inference measurements by default.', flush=True)
    print('Time budget is checked between batches; one batch can extend beyond it.', flush=True)
    started = time.perf_counter()
    train_times, eval_times = [], []
    warmup_times = {}
    budget_reached = False
    for phase, count in [('train', args.steps), ('val', args.eval_steps)]:
        model.train(phase == 'train')
        for step in range(count + 1):
            if time.perf_counter() - started >= args.max_seconds:
                budget_reached = True
                break
            before = time.perf_counter()
            inputs, targets = batch(phase, step)
            if phase == 'train':
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                if logits.shape != (batch_size, 8):
                    raise ValueError('Unexpected model output shape')
                loss = loss_fn(logits, targets)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite training loss')
                loss.backward()
                optimizer.step()
            else:
                with torch.no_grad():
                    logits = model(inputs)
                    loss = loss_fn(logits, targets)
                    probabilities = torch.softmax(logits, dim=1)
                    if not torch.isfinite(loss) or not torch.isfinite(probabilities).all():
                        raise ValueError('Non-finite validation output')
            elapsed = time.perf_counter() - before
            if step == 0:
                warmup_times[phase] = elapsed
            else:
                (train_times if phase == 'train' else eval_times).append(elapsed)
            label = 'warm-up' if step == 0 else f'measured batch {step}/{count}'
            print(f'{phase} {label}: {elapsed:.3f} s', flush=True)
        if budget_reached:
            break
    weights_changed = not torch.equal(first_weights, model.conv1.weight.detach())
    if not weights_changed:
        raise RuntimeError('No model weight update was observed')

    estimates = None
    if len(train_times) >= 2 and len(eval_times) >= 2:
        median_seconds = estimate_seconds(statistics.median(train_times), statistics.median(eval_times),
                                          study['split_sizes'], batch_size, config['epochs'])
        fast_seconds = estimate_seconds(min(train_times), min(eval_times), study['split_sizes'], batch_size, config['epochs'])
        slow_seconds = estimate_seconds(max(train_times), max(eval_times), study['split_sizes'], batch_size, config['epochs'])
        estimates = {'one_seed_hours': median_seconds / 3600,
                     'all_seeds_hours': median_seconds * len(config['seeds']) / 3600,
                     'observed_batch_range_one_seed_hours': [fast_seconds / 3600, slow_seconds / 3600]}
    report = {
        'purpose': 'runtime_estimate_only', 'full_training_complete': False, 'checkpoint_saved': False,
        'upstream_commit': source['commit'], 'model_sha256': expected_model,
        'data_sha256': raw_sha, 'configuration_sha256': digest(config_path),
        'lockfile_sha256': digest(ROOT / 'pixi.lock'), 'benchmark_script_sha256': digest(Path(__file__)),
        'python': platform.python_version(), 'pytorch': str(torch.__version__), 'numpy': np.__version__,
        'platform': platform.platform(), 'batch_size': batch_size, 'torch_num_threads': torch.get_num_threads(),
        'seed': seed, 'parameter_count': sum(p.numel() for p in model.parameters()),
        'warmup_seconds': warmup_times, 'training_batch_seconds': train_times,
        'inference_batch_seconds': eval_times, 'timing_wall_seconds': time.perf_counter() - started,
        'budget_reached': budget_reached, 'weights_changed': weights_changed,
        'peak_process_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        'estimated_compute_time': estimates,
        'estimate_assumptions': 'Full training plus validation each epoch and final test inference; excludes metric calculation, I/O, checkpoint copies, startup and thermal slowdown. Batch range is not a confidence interval. Full-run memory may be higher.'
    }
    folder = ROOT / 'results/benchmark'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'cpu-timing-{time.time_ns()}.json'
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f"Peak process memory: {report['peak_process_rss_mib']:.0f} MiB")
    if estimates:
        print(f"Approximate compute time for {config['epochs']} epochs, one seed: {estimates['one_seed_hours']:.2f} hours")
        print(f"Approximate compute time for {len(config['seeds'])} seeds: {estimates['all_seeds_hours']:.2f} hours")
        print('Estimate excludes metrics, file I/O and long-run slowdown; it is not a runtime guarantee.')
    else:
        print('Timing budget reached before enough measurements; no full-run estimate produced.')
    print('Saved', path.relative_to(ROOT))
    print('No model checkpoint saved. Full training has NOT been run.')


if __name__ == '__main__':
    main()
