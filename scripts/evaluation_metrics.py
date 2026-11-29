"""BloodMNIST metrics using the official per-class, one-versus-rest AUC definition."""
import numpy as np


def evaluate_probabilities(labels, probabilities, num_classes=8):
    from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

    labels = np.asarray(labels)
    scores = np.asarray(probabilities)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('Labels must be a one-dimensional integer array in sample order')
    if scores.shape != (len(labels), num_classes) or not len(labels):
        raise ValueError('Probability rows/classes do not match labels and class count')
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('Probabilities must be finite and between zero and one')
    if not np.allclose(scores.sum(axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError('Probabilities must sum to one for every sample')
    if not np.array_equal(np.unique(labels), np.arange(num_classes)):
        raise ValueError('Evaluation requires all expected classes and no invalid labels')
    predictions = scores.argmax(axis=1)
    class_auc = [float(roc_auc_score((labels == i).astype(int), scores[:, i]))
                 for i in range(num_classes)]
    matrix = confusion_matrix(labels, predictions, labels=np.arange(num_classes))
    return {'accuracy': float(accuracy_score(labels, predictions)),
            'macro_ovr_auc': float(sum(class_auc) / num_classes),
            'per_class_auc': class_auc, 'confusion_matrix': matrix.tolist(),
            'n_samples': int(len(labels))}
