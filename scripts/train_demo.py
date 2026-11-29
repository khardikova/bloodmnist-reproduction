"""Five-epoch CPU demonstration with epoch-boundary resume; never full retraining."""
from pathlib import Path
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import os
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


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False, suffix='.tmp') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
        temporary = Path(handle.name)
    temporary.replace(path)


def atomic_torch_save(path, value):
    import torch
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    os.close(descriptor)
    temporary = Path(name)
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_progress(folder, state, fingerprint):
    # Alternate slots: the previous pointer stays usable until the new file is complete.
    name = f"progress-{state['epoch'] % 2}.pt"
    path = folder / name
    atomic_torch_save(path, state)
    atomic_json(folder / 'progress.json', {'fingerprint': fingerprint, 'epoch': state['epoch'],
                                         'file': name, 'sha256': digest(path)})


def load_progress(folder, fingerprint):
    import torch
    pointer = json.loads((folder / 'progress.json').read_text())
    if pointer['fingerprint'] != fingerprint or pointer['file'] not in ('progress-0.pt', 'progress-1.pt'):
        raise ValueError('Progress has different provenance or an invalid filename')
    path = folder / pointer['file']
    if digest(path) != pointer['sha256']:
        raise ValueError('Progress checksum mismatch; stopping instead of resuming altered state')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['fingerprint'] != fingerprint or state['epoch'] != pointer['epoch']:
        raise ValueError('Progress metadata does not match its checkpoint')
    return state


def check_completed(folder, provenance, smoke):
    manifest = json.loads((folder / 'manifest.json').read_text())
    required = {'summary.json', 'learning-curve.tsv', 'best_model.pth'}
    if not smoke:
        required.update({'test-predictions.npz', 'test-confusion.tsv'})
    if manifest.get('inputs') != provenance or manifest.get('status') != 'complete' or not required.issubset(manifest.get('outputs', {})):
        raise ValueError('Completed demo provenance or required outputs do not match')
    for name, expected in manifest['outputs'].items():
        if Path(name).name != name or not (folder / name).is_file() or digest(folder / name) != expected:
            raise ValueError(f'Completed demo output is missing or modified: {name}')
    return json.loads((folder / 'summary.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-test', action='store_true', help='One epoch on tiny balanced subsets; no test-set evaluation')
    args = parser.parse_args()
    import numpy as np
    import sklearn
    import torch
    from evaluation_metrics import evaluate_probabilities

    config_path = ROOT / 'config/training-demo.json'
    config = json.loads(config_path.read_text())
    if config['profile'] != 'demo' or config['epochs'] != 5 or config['seeds'] != [0]:
        raise ValueError('This command only supports the agreed five-epoch, seed-0 demonstration')
    if config['device'] != 'cpu' or config['pretrained'] or config['evaluate_test_during_training']:
        raise ValueError('Expected CPU training from scratch with test evaluation only after checkpoint selection')
    if (config['model'], config['image_size'], config['in_channels'], config['num_classes']) != ('medmnist_small_image_resnet18', 28, 3, 8):
        raise ValueError('Expected the BloodMNIST small-image ResNet-18')
    if config['augmentation'] != 'none' or config['num_workers'] != 0 or not config['shuffle_train'] or config['drop_last']:
        raise ValueError('Unexpected data-loading or augmentation settings')
    if config['loss'] != 'cross_entropy' or config['optimizer']['name'] != 'Adam' or config['scheduler']['name'] != 'MultiStepLR':
        raise ValueError('Expected cross entropy, Adam and MultiStepLR')
    if config['scheduler']['milestones'] != [50, 75] or config['scheduler']['step_at'] != 'end_of_epoch':
        raise ValueError('The demo retains the original schedule milestones [50, 75]')
    if config['checkpoint_selection'] != 'highest_validation_macro_ovr_auc' or config['tie_break'] != 'earliest_epoch':
        raise ValueError('Unexpected checkpoint selection rule')
    effective = copy.deepcopy(config)
    if args.smoke_test:
        effective.update(profile='smoke', epochs=1, batch_size=8)
    torch.set_num_threads(effective['torch_num_threads'])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = effective['seeds'][0]
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    study = json.loads((ROOT / 'config/study.json').read_text())
    raw_path = ROOT / 'data/raw/bloodmnist.npz'
    raw_sha = digest(raw_path)
    if raw_sha != (ROOT / 'metadata/data.sha256').read_text().split()[0]:
        raise ValueError('Dataset checksum mismatch')
    source = json.loads((ROOT / 'metadata/model-source.json').read_text())
    model_path = ROOT / 'scripts/vendor/medmnist_models.py'
    model_sha = digest(model_path)
    if model_sha != next(row['sha256'] for row in source['files'] if row['path'] == 'scripts/vendor/medmnist_models.py'):
        raise ValueError('Model source checksum mismatch')
    provenance = {
        'profile': effective['profile'], 'effective_config': effective,
        'subset_policy': 'first 4 training and 2 validation images per class' if args.smoke_test else 'full official train and validation splits',
        'data_sha256': raw_sha, 'model_sha256': model_sha, 'upstream_commit': source['commit'],
        'config_sha256': digest(config_path), 'study_sha256': digest(ROOT / 'config/study.json'),
        'lockfile_sha256': digest(ROOT / 'pixi.lock'),
        'code': {name: digest(ROOT / 'scripts' / name) for name in ['train_demo.py', 'evaluation_metrics.py']},
        'python': platform.python_version(), 'numpy': np.__version__, 'pytorch': str(torch.__version__),
        'scikit_learn': sklearn.__version__, 'platform': platform.platform(),
        'torch_build_sha256': hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        'deterministic_algorithms': True, 'interop_threads': 1
    }
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    base = ROOT / 'results' / ('smoke-training' if args.smoke_test else 'training-demo')
    folder = base / fingerprint[:20]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'manifest.json').exists():
        summary = check_completed(folder, provenance, args.smoke_test)
        print('Reusing completed results: inputs, code, environment and output hashes match.', flush=True)
    else:
        arrays = {}
        with np.load(raw_path, allow_pickle=False) as archive:
            for split in ('train', 'val'):
                x, y = archive[f'{split}_images'], archive[f'{split}_labels']
                if x.shape != (study['split_sizes'][split], 28, 28, 3) or x.dtype != np.uint8:
                    raise ValueError(f'Unexpected {split} images')
                if y.shape != (len(x), 1) or not np.issubdtype(y.dtype, np.integer):
                    raise ValueError(f'Unexpected {split} labels')
                y = y.ravel()
                if not np.array_equal(np.unique(y), np.arange(8)):
                    raise ValueError('Expected all eight classes')
                if args.smoke_test:
                    per_class = 4 if split == 'train' else 2
                    indices = np.concatenate([np.flatnonzero(y == i)[:per_class] for i in range(8)])
                    x, y = x[indices], y[indices]
                arrays[split] = (x, y)
        spec = importlib.util.spec_from_file_location('reference_model', model_path)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        model = reference.ResNet18(in_channels=3, num_classes=8).cpu()
        opt = effective['optimizer']
        optimizer = torch.optim.Adam(model.parameters(), lr=opt['lr'], betas=tuple(opt['betas']),
                                     eps=opt['eps'], weight_decay=opt['weight_decay'], amsgrad=opt['amsgrad'])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=effective['scheduler']['milestones'], gamma=effective['scheduler']['gamma'])
        loss_fn = torch.nn.CrossEntropyLoss()
        mean = torch.tensor(effective['normalization']['mean']).view(1, 3, 1, 1)
        std = torch.tensor(effective['normalization']['std']).view(1, 3, 1, 1)
        batch_size = effective['batch_size']

        def convert(x):
            value = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().float()
            return value.div_(effective['normalization']['uint8_divisor']).sub_(mean).div_(std)

        def predict(x, y):
            model.eval()
            scores = np.empty((len(x), 8), dtype=np.float32)
            loss_sum = 0.0
            with torch.inference_mode():
                for start in range(0, len(x), batch_size):
                    stop = min(start + batch_size, len(x))
                    logits = model(convert(x[start:stop]))
                    targets = torch.from_numpy(y[start:stop].astype(np.int64))
                    loss_sum += float(loss_fn(logits, targets)) * (stop - start)
                    scores[start:stop] = torch.softmax(logits, dim=1).numpy()
            metrics = evaluate_probabilities(y, scores)
            metrics['loss'] = loss_sum / len(x)
            return scores, metrics

        history, best_state, best_auc, best_epoch, completed = [], None, -1.0, 0, 0
        if (folder / 'progress.json').exists():
            state = load_progress(folder, fingerprint)
            model.load_state_dict(state['net'], strict=True)
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            torch.set_rng_state(state['torch_rng'])
            shuffle.set_state(state['shuffle_rng'])
            history, best_state = state['history'], state['best_net']
            best_auc, best_epoch, completed = state['best_auc'], state['best_epoch'], state['epoch']
            del state
            if completed < 1 or completed > effective['epochs'] or len(history) != completed:
                raise ValueError('Inconsistent saved training progress')
            print(f'Resuming after completed epoch {completed}.', flush=True)
        print(f"{effective['profile'].upper()}: {effective['epochs']} epoch(s), {len(arrays['train'][0]):,} training images, seed {seed}, batch {batch_size}.", flush=True)
        for epoch in range(completed + 1, effective['epochs'] + 1):
            started = time.perf_counter()
            model.train()
            x, y = arrays['train']
            order = torch.randperm(len(x), generator=shuffle).numpy()
            loss_sum = 0.0
            current_lr = float(optimizer.param_groups[0]['lr'])
            for start in range(0, len(x), batch_size):
                indices = order[start:start + batch_size]
                inputs = convert(x[indices])
                targets = torch.from_numpy(y[indices].astype(np.int64))
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(inputs), targets)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite training loss; no epoch checkpoint written')
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(indices)
                batch = start // batch_size + 1
                if batch == 1 or batch % 10 == 0 or start + batch_size >= len(x):
                    print(f'Epoch {epoch}/{effective["epochs"]}: trained {min(start + batch_size, len(x)):,}/{len(x):,} images', flush=True)
            _, validation = predict(*arrays['val'])
            if validation['macro_ovr_auc'] > best_auc:
                best_auc, best_epoch = validation['macro_ovr_auc'], epoch
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            scheduler.step()
            history.append({'epoch': epoch, 'learning_rate': current_lr,
                            'train_loss': loss_sum / len(x), 'val_loss': validation['loss'],
                            'val_accuracy': validation['accuracy'], 'val_macro_ovr_auc': validation['macro_ovr_auc'],
                            'epoch_seconds_before_checkpoint': time.perf_counter() - started})
            save_progress(folder, {
                'fingerprint': fingerprint, 'epoch': epoch, 'net': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'torch_rng': torch.get_rng_state(), 'shuffle_rng': shuffle.get_state(),
                'best_net': best_state, 'best_auc': best_auc, 'best_epoch': best_epoch, 'history': history
            }, fingerprint)
            print(f"Epoch {epoch} saved: val accuracy={validation['accuracy']:.4f}; val AUC={validation['macro_ovr_auc']:.4f}; best epoch={best_epoch}; elapsed={time.perf_counter()-started:.0f}s", flush=True)
        # Read back the saved state before final evaluation, exercising serialization even in smoke mode.
        verified = load_progress(folder, fingerprint)
        model.load_state_dict(verified['best_net'], strict=True)
        if verified['best_epoch'] != best_epoch:
            raise ValueError('Checkpoint read-back disagrees with selected best epoch')
        del verified
        model.eval()
        with torch.inference_mode():
            check = model(torch.zeros(2, 3, 28, 28))
            if check.shape != (2, 8) or not torch.isfinite(check).all():
                raise ValueError('Saved model failed its forward-pass check')
        test_metrics = None
        final_files = ['best_model.pth', 'learning-curve.tsv', 'summary.json']
        if not args.smoke_test:
            print('Training complete. Evaluating the validation-selected checkpoint on the test split once.', flush=True)
            with np.load(raw_path, allow_pickle=False) as archive:
                test_x, raw_test_y = archive['test_images'], archive['test_labels']
            if test_x.shape != (study['split_sizes']['test'], 28, 28, 3) or test_x.dtype != np.uint8 or raw_test_y.shape != (len(test_x), 1):
                raise ValueError('Unexpected test data')
            test_y = raw_test_y.ravel()
            scores, test_metrics = predict(test_x, test_y)
            np.savez_compressed(folder / 'test-predictions.npz', sample_index=np.arange(len(test_y)),
                                y_true=test_y, y_pred=scores.argmax(axis=1), probabilities=scores)
            with (folder / 'test-confusion.tsv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
                writer.writerow(['true_class / predicted_class', *study['labels']])
                writer.writerows([[name, *row] for name, row in zip(study['labels'], test_metrics['confusion_matrix'])])
            final_files += ['test-predictions.npz', 'test-confusion.tsv']
        atomic_torch_save(folder / 'best_model.pth', {'net': model.state_dict(), 'profile': effective['profile'],
                                                     'epoch': best_epoch, 'fingerprint': fingerprint})
        with (folder / 'learning-curve.tsv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]), delimiter='\t', lineterminator='\n')
            writer.writeheader()
            writer.writerows(history)
        summary = {'profile': effective['profile'], 'seed': seed, 'epochs_completed': effective['epochs'],
                   'training_images': len(arrays['train'][0]), 'validation_images': len(arrays['val'][0]),
                   'best_epoch': best_epoch, 'best_validation_macro_ovr_auc': best_auc,
                   'test_metrics': test_metrics, 'history': history,
                   'full_retraining_performed': False,
                   'interpretation': 'Software smoke test, not a research result.' if args.smoke_test else 'Five-epoch training demonstration from random initialization; not full training reproduction or a comparable three-run benchmark.'}
        atomic_json(folder / 'summary.json', summary)
        atomic_json(folder / 'manifest.json', {'status': 'complete', 'inputs': provenance,
                    'fingerprint': fingerprint, 'outputs': {name: digest(folder / name) for name in final_files}})
    atomic_json(base / 'latest.json', {'run_directory': folder.relative_to(ROOT).as_posix(),
                                      'summary': (folder / 'summary.json').relative_to(ROOT).as_posix(),
                                      'fingerprint': fingerprint})
    print(f"\n{summary['profile'].upper()} complete: {summary['epochs_completed']} epoch(s), best epoch {summary['best_epoch']}.")
    print(f"Best validation AUC: {summary['best_validation_macro_ovr_auc']:.6f}")
    if summary['test_metrics'] is not None:
        print(f"Demo test accuracy: {summary['test_metrics']['accuracy']:.6f}")
        print(f"Demo test AUC: {summary['test_metrics']['macro_ovr_auc']:.6f}")
    print(summary['interpretation'])
    print('Results:', folder.relative_to(ROOT))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit('Interrupted. Run the same command to resume from the last completed epoch, if one was saved.')
