import torch

from data.datasets import MVTecBottleDataset
from models.dino_features import DINOFeatureExtractor
from models.memory_bank import NormalMemoryBank
from baselines.dino_knn import DINONearestNeighbor


dataset = MVTecBottleDataset()

test_samples = dataset.get_test_samples()

good_samples = [
    sample
    for sample in test_samples
    if sample["label"] == 0
]

sample = good_samples[0]

print("Test image:")
print(sample["image_path"])

extractor = DINOFeatureExtractor()

memory = torch.load(
    "results/normal_memory.pt",
    map_location="cpu"
)

detector = DINONearestNeighbor(memory)

test_features = extractor.extract_patch_features(
    str(sample["image_path"])
)

result = detector.score(test_features)

patch_scores = result["patch_scores"]

print("\nNumber of patches:")
print(len(patch_scores))

print("\nMinimum patch score:")
print(patch_scores.min().item())

print("\nMaximum patch score:")
print(patch_scores.max().item())

print("\nMean patch score:")
print(patch_scores.mean().item())

print("\nResidual matrix shape:")
print(result["residuals"].shape)