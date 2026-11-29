"""Compare all three released runs across host and container; never train."""
from pathlib import Path
import argparse
import json
import numpy as np
from report_results import load_result

ATOL = 1e-6
RTOL = 1e-5


def compare(root, container_root):
    host = load_result(root, 'released-evaluation')
    container = load_result(container_root, 'released-evaluation')
    a, b = host['manifest']['inputs'], container['manifest']['inputs']
    # OS/path fingerprints may differ. These scientific inputs must agree exactly.
    for key in ['dataset_sha256', 'model_sha256', 'upstream_commit', 'checkpoints',
                'configuration_sha256', 'study_configuration_sha256',
                'checkpoint_manifest_sha256', 'lockfile_sha256', 'code',
                'python', 'numpy', 'pytorch', 'scikit_learn', 'device',
                'torch_num_threads', 'torch_num_interop_threads']:
        if a[key] != b[key]:
            raise ValueError(f'Host/container input or software differs: {key}')
    rows = []
    for number in (1, 2, 3):
        name = f'released_run_{number}'
        with np.load(host['folder'] / f'{name}-predictions.npz', allow_pickle=False) as h, \
                np.load(container['folder'] / f'{name}-predictions.npz', allow_pickle=False) as c:
            for key in ['sample_index', 'y_true', 'y_pred']:
                np.testing.assert_array_equal(h[key], c[key], err_msg=f'{name}: {key}')
            np.testing.assert_allclose(h['probabilities'], c['probabilities'],
                                       rtol=RTOL, atol=ATOL, equal_nan=False,
                                       err_msg=f'{name}: probabilities')
            maximum = float(np.max(np.abs(h['probabilities'] - c['probabilities'])))
        hm = host['summary']['runs'][number - 1]
        cm = container['summary']['runs'][number - 1]
        for key in ['accuracy', 'macro_ovr_auc']:
            np.testing.assert_allclose(hm[key], cm[key], rtol=0, atol=1e-8,
                                       equal_nan=False, err_msg=f'{name}: {key}')
        rows.append({'run': name, 'max_probability_absolute_difference': maximum,
                     'accuracy': cm['accuracy'], 'macro_ovr_auc': cm['macro_ovr_auc']})
        print(f'{name}: predictions and metrics agree; max probability difference={maximum:.3g}')
    return {'status': 'passed', 'training_performed': False,
            'host_fingerprint': host['manifest']['fingerprint'],
            'container_fingerprint': container['manifest']['fingerprint'],
            'probability_atol': ATOL, 'probability_rtol': RTOL,
            'metric_atol': 1e-8, 'predicted_labels_match_exactly': True, 'runs': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('container_root', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(Path(__file__).resolve().parents[1], args.container_root), indent=2))
