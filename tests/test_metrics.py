import numpy as np
import pytest
import torch
from evaluation.metrics import calculate_auprc, calculate_auroc, calculate_confusion_counts, calculate_fpr_at_threshold, calculate_tpr_at_threshold, false_positive_inflation, percentile_image_score, top_k_image_score


def test_classification_metrics():
    labels=[0,0,1,1]; scores=torch.tensor([0.,.2,.8,1.])
    assert calculate_auroc(labels,scores)==1 and calculate_auprc(labels,scores)==1
    assert calculate_confusion_counts(labels,scores,.5)=={"tn":2,"fp":0,"fn":0,"tp":2}
    assert calculate_fpr_at_threshold(labels,scores,.5)==0 and calculate_tpr_at_threshold(labels,scores,.5)==1
    assert false_positive_inflation(.1,.2)==pytest.approx(2)


def test_scoring_helpers():
    values=np.arange(10); assert top_k_image_score(values,3)==8 and percentile_image_score(values,100)==9
