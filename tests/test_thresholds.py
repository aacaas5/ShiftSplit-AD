import pytest
from evaluation.thresholds import threshold_from_normal_quantile, threshold_from_target_fpr


def test_normal_thresholds():
    assert threshold_from_normal_quantile([0,1,2,3],.5)==pytest.approx(1.5)
    assert threshold_from_target_fpr([0,1,2,3],.25)==pytest.approx(2.25)
