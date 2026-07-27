import torch
from models.shiftsplit import ShiftSplit


def test_shrink_and_decomposition():
    R=torch.randn(8,5); model=ShiftSplit(1,1,3,device="cpu")
    assert model.low_rank_shrink(R).shape==R.shape and model.row_sparse_shrink(R).shape==R.shape
    result=model.decompose(R); assert {"R","L","S"}.issubset(result)
    assert all(torch.isfinite(result[k]).all() for k in "RLS")
    assert torch.count_nonzero(ShiftSplit(1,1e6,1,device="cpu").row_sparse_shrink(R))==0
