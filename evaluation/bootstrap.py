import numpy as np
from evaluation.metrics import calculate_auroc


def bootstrap_auroc_ci(labels, scores, num_bootstrap=2000, confidence=0.95, seed=42):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("labels and scores must be paired one-dimensional arrays")
    point = calculate_auroc(labels, scores)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(num_bootstrap):
        indices = rng.integers(0, len(labels), len(labels))
        sampled_labels = labels[indices]
        if np.unique(sampled_labels).size < 2:
            continue
        estimates.append(calculate_auroc(sampled_labels, scores[indices]))
    if not estimates:
        raise ValueError("No valid bootstrap samples contained both classes")
    alpha = (1 - confidence) / 2
    return {
        "point_estimate": point,
        "lower_bound": float(np.quantile(estimates, alpha)),
        "upper_bound": float(np.quantile(estimates, 1 - alpha)),
        "valid_bootstrap_count": len(estimates),
    }
