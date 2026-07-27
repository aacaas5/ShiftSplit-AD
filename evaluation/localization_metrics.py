import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


def upsample_anomaly_map(anomaly_map, output_size):
    """Bilinearly upsample a patch grid to (height, width)."""
    tensor = torch.as_tensor(anomaly_map, dtype=torch.float32)[None, None]
    return F.interpolate(tensor, size=output_size, mode="bilinear", align_corners=False)[0, 0].numpy()


def pixel_auroc(masks, maps):
    return float(roc_auc_score(np.asarray(masks).reshape(-1), np.asarray(maps).reshape(-1)))


def pixel_auprc(masks, maps):
    return float(average_precision_score(np.asarray(masks).reshape(-1), np.asarray(maps).reshape(-1)))
