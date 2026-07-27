import torch
from baselines.dino_knn import DINONearestNeighbor


def test_chunking_matches_full():
    torch.manual_seed(1); memory=torch.randn(23,5); test=torch.randn(7,5); detector=DINONearestNeighbor(memory)
    full=detector.score(test); chunked=detector.score(test,4)
    assert torch.allclose(full["patch_scores"],chunked["patch_scores"],atol=1e-6)
    assert torch.equal(full["nearest_indices"],chunked["nearest_indices"])
