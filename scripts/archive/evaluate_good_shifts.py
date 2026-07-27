import torch
from PIL import Image
import numpy as np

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

print("Number of good test images:", len(good_samples))


extractor = DINOFeatureExtractor()

memory = torch.load(
    "results/normal_memory.pt",
    map_location="cpu"
)

detector = DINONearestNeighbor(memory)


def get_image_score(image):
    features = extractor.extract_patch_features_from_image(image)

    result = detector.score(features)

    patch_scores = result["patch_scores"]

    mean_score = patch_scores.mean().item()
    max_score = patch_scores.max().item()

    return mean_score, max_score


all_results = {
    "clean": [],
    "bright": [],
    "contrast": [],
    "blur": [],
    "noise": [],
}


for index, sample in enumerate(good_samples):

    image = Image.open(
        sample["image_path"]
    ).convert("RGB")

    versions = {
        "clean": image,
        "bright": apply_brightness(image, factor=1.5),
        "contrast": apply_contrast(image, factor=1.5),
        "blur": apply_blur(image, radius=2),
        "noise": apply_noise(image, std=20),
    }

    print(
        f"\nImage {index + 1}/{len(good_samples)}:"
        f" {sample['image_path'].name}"
    )

    for shift_name, shifted_image in versions.items():

        mean_score, max_score = get_image_score(
            shifted_image
        )

        all_results[shift_name].append(
            {
                "mean": mean_score,
                "max": max_score,
            }
        )

        print(
            f"{shift_name:10s} "
            f"mean={mean_score:.4f} "
            f"max={max_score:.4f}"
        )


print("\n==============================")
print("FINAL AVERAGES")
print("==============================")

for shift_name, results in all_results.items():

    mean_scores = [
        result["mean"]
        for result in results
    ]

    max_scores = [
        result["max"]
        for result in results
    ]

    average_mean = np.mean(mean_scores)
    average_max = np.mean(max_scores)

    print(
        f"{shift_name:10s} "
        f"avg_mean={average_mean:.4f} "
        f"avg_max={average_max:.4f}"
    )