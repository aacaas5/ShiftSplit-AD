import torch
from evaluation.decomposition_metrics import active_row_count, energy_fraction_L, matrix_energy, relative_reconstruction_error, spatial_energy_patch_count, svd_energy_component_count


def test_decomposition_metrics():
    R=torch.eye(4); L=R.clone(); S=torch.zeros_like(R)
    assert relative_reconstruction_error(R,L,S)==0 and matrix_energy(R)==4
    assert active_row_count(S)==0 and spatial_energy_patch_count(S,.8)==0
    assert svd_energy_component_count(R,.9)==4 and energy_fraction_L(R,L)>.99
