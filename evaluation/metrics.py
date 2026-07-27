import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


def _numpy(values):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def calculate_auroc(labels, scores):
    return float(roc_auc_score(_numpy(labels), _numpy(scores)))


def calculate_auprc(labels, scores):
    return float(average_precision_score(_numpy(labels), _numpy(scores)))


def calculate_confusion_counts(labels, scores, threshold):
    labels = _numpy(labels).astype(int)
    predictions = _numpy(scores) >= threshold
    return {
        "tn": int(np.sum((labels == 0) & ~predictions)),
        "fp": int(np.sum((labels == 0) & predictions)),
        "fn": int(np.sum((labels == 1) & ~predictions)),
        "tp": int(np.sum((labels == 1) & predictions)),
    }


def calculate_fpr_at_threshold(labels, scores, threshold):
    counts = calculate_confusion_counts(labels, scores, threshold)
    return counts["fp"] / max(counts["fp"] + counts["tn"], 1)


def calculate_tpr_at_threshold(labels, scores, threshold):
    counts = calculate_confusion_counts(labels, scores, threshold)
    return counts["tp"] / max(counts["tp"] + counts["fn"], 1)


def false_positive_inflation(clean_fpr, shifted_fpr, epsilon=1e-8):
    return float((shifted_fpr + epsilon) / (clean_fpr + epsilon))


def robustness_degradation(clean_metric, shifted_metric, epsilon=1e-8):
    return float((clean_metric - shifted_metric) / (abs(clean_metric) + epsilon))


def top_k_image_score(patch_scores, k):
    values = _numpy(patch_scores).reshape(-1)
    if k <= 0:
        raise ValueError("k must be positive")
    return float(np.mean(np.sort(values)[-min(k, len(values)):]))


def percentile_image_score(patch_scores, percentile):
    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100")
    return float(np.percentile(_numpy(patch_scores), percentile))
