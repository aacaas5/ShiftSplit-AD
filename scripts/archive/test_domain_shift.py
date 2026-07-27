import torch
from PIL import Image

from data.datasets import MVTecBottleDataset
from data.shifts import (
    apply_brightness,
    apply_contrast,
    apply_blur,
    apply_noise,
)

from models.dino_features import DINOFeatureExtractor
from baselines.dino_knn import DINONearestNeighbor


dataset = MVTecBottleDataset()

test_samples = dataset.get_test_samples()

good_samples = [
    sample
    for sample in test_samples
    if sample["label"] == 0
]

sample = good_samples[0]

image = Image.open(
    sample["image_path"]
).convert("RGB")


extractor = DINOFeatureExtractor()

memory = torch.load(
    "results/normal_memory.pt",
    map_location="cpu"
)

detector = DINONearestNeighbor(memory)


def get_score(image):
    features = (
        extractor
        .extract_patch_features_from_image(image)
    )

    result = detector.score(features)

    patch_scores = result["patch_scores"]

    return {
        "mean": patch_scores.mean().item(),
        "max": patch_scores.max().item(),
    }


versions = {
    "clean": image,

    "bright": apply_brightness(
        image,
        factor=1.5
    ),

    "contrast": apply_contrast(
        image,
        factor=1.5
    ),

    "blur": apply_blur(
        image,
        radius=2
    ),

    "noise": apply_noise(
        image,
        std=20
    ),
}


print("\nTesting harmless domain shifts\n")

for name, version in versions.items():

    scores = get_score(version)

    print(
        f"{name:10s} "
        f"mean={scores['mean']:.4f} "
        f"max={scores['max']:.4f}"
    )