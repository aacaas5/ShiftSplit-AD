import numpy as np
import torch


def _normal_array(scores):
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().cpu().numpy()
    values = np.asarray(scores, dtype=float).reshape(-1)
    if not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("normal_scores must contain finite values")
    return values


def threshold_from_normal_quantile(normal_scores, quantile):
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between 0 and 1")
    return float(np.quantile(_normal_array(normal_scores), quantile))


def threshold_from_target_fpr(normal_scores, target_fpr):
    if not 0 <= target_fpr <= 1:
        raise ValueError("target_fpr must be between 0 and 1")
    return threshold_from_normal_quantile(normal_scores, 1 - target_fpr)
