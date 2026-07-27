import torch


def _tensor(x):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def matrix_energy(x):
    return float(torch.sum(_tensor(x).float() ** 2).item())


def row_strengths(x):
    return torch.linalg.vector_norm(_tensor(x).float(), dim=1)


def residual_component_E(R, L, S):
    return _tensor(R) - _tensor(L) - _tensor(S)


def relative_reconstruction_error(R, L, S):
    R = _tensor(R).float()
    return float((torch.linalg.norm(residual_component_E(R, L, S)) /
                  (torch.linalg.norm(R) + 1e-8)).item())


def active_row_count(x, threshold=1e-6):
    return int(torch.sum(row_strengths(x) > threshold).item())


def _energy_count(values, target_fraction):
    if not 0 < target_fraction <= 1:
        raise ValueError("target_fraction must be in (0, 1]")
    energy = torch.sort(values.float() ** 2, descending=True).values
    if energy.sum() <= 0:
        return 0
    return int(torch.searchsorted(torch.cumsum(energy, 0), energy.sum() * target_fraction).item() + 1)


def spatial_energy_patch_count(x, target_fraction):
    return _energy_count(row_strengths(x), target_fraction)


def svd_energy_component_count(x, target_fraction):
    singular_values = torch.linalg.svdvals(_tensor(x).float())
    return _energy_count(singular_values, target_fraction)


def energy_fraction_L(R, L):
    return matrix_energy(L) / (matrix_energy(R) + 1e-8)


def energy_fraction_S(R, S):
    return matrix_energy(S) / (matrix_energy(R) + 1e-8)
