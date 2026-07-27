import torch


class DINONearestNeighbor:
    def __init__(self, memory_bank):
        self.memory_bank = memory_bank

    def score(self, test_features, chunk_size=None):
        """
        test_features shape:
            [num_test_patches, feature_dim]

        memory_bank shape:
            [num_normal_patches, feature_dim]
        """

        test_features = test_features.cpu()
        memory = self.memory_bank.cpu()

        if chunk_size is None:
            distances = torch.cdist(test_features, memory, p=2)
            min_distances, min_indices = torch.min(distances, dim=1)
        else:
            if chunk_size <= 0:
                raise ValueError("chunk_size must be positive")
            min_distances = torch.full((len(test_features),), float("inf"))
            min_indices = torch.zeros(len(test_features), dtype=torch.long)
            for start in range(0, len(memory), chunk_size):
                chunk = memory[start:start + chunk_size]
                chunk_distances = torch.cdist(test_features, chunk, p=2)
                values, indices = torch.min(chunk_distances, dim=1)
                better = values < min_distances
                min_distances[better] = values[better]
                min_indices[better] = indices[better] + start

        nearest_normal_features = memory[min_indices]

        residuals = (
            test_features
            -
            nearest_normal_features
        )

        return {
            "patch_scores": min_distances,
            "nearest_indices": min_indices,
            "residuals": residuals,
        }
