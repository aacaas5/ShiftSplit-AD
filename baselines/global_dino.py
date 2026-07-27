import torch


class GlobalDINONearestNeighbor:
    def __init__(self, normal_patch_features, patches_per_image=256):
        if len(normal_patch_features) % patches_per_image:
            raise ValueError("Memory size is not divisible by patches_per_image")
        self.memory = normal_patch_features.reshape(-1, patches_per_image, normal_patch_features.shape[1]).mean(1)

    def score(self, patch_features):
        feature = patch_features.mean(0, keepdim=True).cpu()
        return float(torch.cdist(feature, self.memory.cpu()).min().item())
