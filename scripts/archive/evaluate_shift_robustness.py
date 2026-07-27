import torch
import numpy as np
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
from evaluation.metrics import calculate_auroc


# ---------------------------------------------------------
# 1. Make random noise reproducible
# ---------------------------------------------------------

np.random.seed(42)


# ---------------------------------------------------------
# 2. Load dataset
# ---------------------------------------------------------

dataset = MVTecBottleDataset()

test_samples = dataset.get_test_samples()


good_samples = [
    sample
    for sample in test_samples
    if sample["label"] == 0
]


defect_samples = [
    sample
    for sample in test_samples
    if sample["label"] == 1
]


print("Good images:", len(good_samples))
print("Defective images:", len(defect_samples))


# ---------------------------------------------------------
# 3. Load DINOv2
# ---------------------------------------------------------

extractor = DINOFeatureExtractor()


# ---------------------------------------------------------
# 4. Load normal memory bank
# ---------------------------------------------------------

memory = torch.load(
    "results/normal_memory.pt",
    map_location="cpu"
)


detector = DINONearestNeighbor(memory)


# ---------------------------------------------------------
# 5. Function for calculating one image anomaly score
# ---------------------------------------------------------

def get_image_score(image):

    features = extractor.extract_patch_features_from_image(
        image
    )

    result = detector.score(features)

    patch_scores = result["patch_scores"]

    # Most suspicious patch becomes image anomaly score
    image_score = patch_scores.max().item()

    return image_score


# ---------------------------------------------------------
# 6. First evaluate defective images
#
# These remain CLEAN in every experiment.
# ---------------------------------------------------------

print("\nEvaluating clean defective images...")

defect_scores = []


for index, sample in enumerate(defect_samples):

    image = Image.open(
        sample["image_path"]
    ).convert("RGB")

    score = get_image_score(image)

    defect_scores.append(score)

    print(
        f"DEFECT {index + 1:02d}/{len(defect_samples)} "
        f"{sample['defect_type']:15s} "
        f"score={score:.4f}"
    )


# ---------------------------------------------------------
# 7. Define harmless shifts for GOOD images
# ---------------------------------------------------------

def make_clean(image):
    return image


def make_bright(image):
    return apply_brightness(
        image,
        factor=1.5
    )


def make_contrast(image):
    return apply_contrast(
        image,
        factor=1.5
    )


def make_blur(image):
    return apply_blur(
        image,
        radius=2
    )


def make_noise(image):
    return apply_noise(
        image,
        std=20
    )


shift_functions = {
    "clean": make_clean,
    "bright": make_bright,
    "contrast": make_contrast,
    "blur": make_blur,
    "noise": make_noise,
}


# ---------------------------------------------------------
# 8. Evaluate GOOD images under every shift
# ---------------------------------------------------------

results = {}


for shift_name, shift_function in shift_functions.items():

    print("\n================================")
    print(f"GOOD IMAGES: {shift_name.upper()}")
    print("================================")

    good_scores = []


    for index, sample in enumerate(good_samples):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")

        shifted_image = shift_function(image)

        score = get_image_score(
            shifted_image
        )

        good_scores.append(score)

        print(
            f"GOOD {index + 1:02d}/{len(good_samples)} "
            f"score={score:.4f}"
        )


    # -----------------------------------------------------
    # 9. Create labels and scores for AUROC
    #
    # good    = 0
    # defect  = 1
    # -----------------------------------------------------

    labels = (
        [0] * len(good_scores)
        +
        [1] * len(defect_scores)
    )


    scores = (
        good_scores
        +
        defect_scores
    )


    auroc = calculate_auroc(
        labels,
        scores
    )


    results[shift_name] = {
        "auroc": auroc,
        "good_mean": np.mean(good_scores),
        "good_min": np.min(good_scores),
        "good_max": np.max(good_scores),
    }


# ---------------------------------------------------------
# 10. Print final robustness table
# ---------------------------------------------------------

print("\n")
print("====================================================")
print("FINAL DOMAIN-SHIFT ROBUSTNESS RESULTS")
print("====================================================")

print(
    f"{'Condition':12s}"
    f"{'Good Mean':>12s}"
    f"{'Good Max':>12s}"
    f"{'AUROC':>12s}"
)

print("-" * 48)


for shift_name, result in results.items():

    print(
        f"{shift_name:12s}"
        f"{result['good_mean']:12.4f}"
        f"{result['good_max']:12.4f}"
        f"{result['auroc']:12.4f}"
    )