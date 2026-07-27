import pytest
import torch
from utils.experiment import image_score


def test_image_score_rules():
    values=torch.arange(10,dtype=torch.float32)
    assert image_score(values,"max")==9 and image_score(values,"top-3")==pytest.approx(8)
    assert image_score(values,"p100")==9
