"""Verify checkpoint compatibility and a tiny forward pass, without dataset evaluation."""
from pathlib import Path
import hashlib
import importlib.util
import json

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            value.update(block)
    return value.hexdigest()


def main():
    import torch

    torch.set_num_threads(2)
    manifest = json.loads((ROOT / 'metadata/checkpoints.json').read_text())
    model_source = json.loads((ROOT / 'metadata/model-source.json').read_text())
    relative_model = 'scripts/vendor/medmnist_models.py'
    model_path = ROOT / relative_model
    expected = next(item['sha256'] for item in model_source['files'] if item['path'] == relative_model)
    if sha256(model_path) != expected:
        raise ValueError('Model source checksum mismatch')
    expected_names = [f'resnet18_28_{i}.pth' for i in (1, 2, 3)]
    if [item['name'] for item in manifest['checkpoints']] != expected_names:
        raise ValueError('Expected the three released 28x28 ResNet-18 runs, in order')
    spec = importlib.util.spec_from_file_location('reference_model', model_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.ResNet18(in_channels=3, num_classes=8).cpu().eval()
    results = []
    for item in manifest['checkpoints']:
        path = ROOT / item['path']
        if sha256(path) != item['sha256']:
            raise ValueError(f"Checkpoint checksum mismatch: {item['name']}")
        # Use the restricted weights loader; do not automatically fall back to arbitrary pickle loading.
        loaded = torch.load(path, map_location='cpu', weights_only=True)
        if isinstance(loaded, dict) and 'net' in loaded:
            state, storage_format = loaded['net'], 'net'
        elif isinstance(loaded, dict) and 'state_dict' in loaded:
            state, storage_format = loaded['state_dict'], 'state_dict'
        elif isinstance(loaded, dict) and loaded and all(isinstance(v, torch.Tensor) for v in loaded.values()):
            state, storage_format = loaded, 'plain_state_dict'
        else:
            raise ValueError(f"Unrecognized checkpoint format: {item['name']}. Stop and inspect the format.")
        model.load_state_dict(state, strict=True)
        if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError(f"Non-finite model values in {item['name']}")
        with torch.inference_mode():
            logits = model(torch.zeros(2, 3, 28, 28))
            if tuple(logits.shape) != (2, 8) or not torch.isfinite(logits).all():
                raise ValueError('Invalid model output in the compatibility check')
            scores = torch.softmax(logits, dim=1)
            torch.testing.assert_close(scores.sum(dim=1), torch.ones(2))
        results.append({'name': item['name'], 'sha256': item['sha256'],
                        'storage_format': storage_format, 'strict_state_dict_load': True,
                        'output_shape': list(logits.shape), 'finite_outputs': True})
        print(f"OK: {item['name']} loads strictly; output shape (2, 8); finite predictions.", flush=True)
        del loaded, state
    report = {'pytorch': str(torch.__version__), 'model_sha256': expected,
              'upstream_commit': model_source['commit'], 'checks': results,
              'purpose': 'checkpoint_compatibility_only', 'dataset_evaluated': False}
    output = ROOT / 'results/checkpoint-validation.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('All three checkpoints are compatible. No dataset metrics or training were run.')
    print('Wrote results/checkpoint-validation.json')


if __name__ == '__main__':
    main()
