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
from models.shiftsplit import ShiftSplit
from evaluation.metrics import calculate_auroc


# ---------------------------------------------------------
# 1. Reproducibility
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
# 3. Load DINO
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
# 5. Load ShiftSplit
# ---------------------------------------------------------

shiftsplit = ShiftSplit(
    lambda_low_rank=10.0,
    lambda_sparse=8.0,
    num_iterations=20,
)


# ---------------------------------------------------------
# 6. Get raw score and residual matrix
# ---------------------------------------------------------

def get_raw_result(image):

    features = extractor.extract_patch_features_from_image(
        image
    )

    result = detector.score(features)

    patch_scores = result["patch_scores"]

    residuals = result["residuals"]

    raw_score = patch_scores.max().item()

    return residuals, raw_score


# ---------------------------------------------------------
# 7. ShiftSplit score
# ---------------------------------------------------------

def get_shiftsplit_score(residual_matrix):

    result = shiftsplit.decompose(
        residual_matrix
    )

    S = result["S"]

    sparse_patch_scores = torch.linalg.vector_norm(
        S,
        ord=2,
        dim=1
    )

    image_score = sparse_patch_scores.max().item()

    return image_score


# ---------------------------------------------------------
# 8. Evaluate defects once
#
# Defects stay clean in all experiments
# ---------------------------------------------------------

print("\nEvaluating clean defective images...")

defect_raw_scores = []
defect_shift_scores = []


for index, sample in enumerate(defect_samples):

    image = Image.open(
        sample["image_path"]
    ).convert("RGB")

    residuals, raw_score = get_raw_result(
        image
    )

    shift_score = get_shiftsplit_score(
        residuals
    )

    defect_raw_scores.append(
        raw_score
    )

    defect_shift_scores.append(
        shift_score
    )

    print(
        f"{index + 1:02d}/{len(defect_samples)} "
        f"{sample['defect_type']:15s} "
        f"raw={raw_score:.2f} "
        f"shift={shift_score:.2f}"
    )


# ---------------------------------------------------------
# 9. Shift functions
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
# 10. Run all conditions
# ---------------------------------------------------------

results = {}


for condition, shift_function in shift_functions.items():

    print("\n======================================")
    print(f"EVALUATING GOOD: {condition.upper()}")
    print("======================================")

    good_raw_scores = []
    good_shift_scores = []


    for index, sample in enumerate(good_samples):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")

        shifted_image = shift_function(
            image
        )

        residuals, raw_score = get_raw_result(
            shifted_image
        )

        shift_score = get_shiftsplit_score(
            residuals
        )

        good_raw_scores.append(
            raw_score
        )

        good_shift_scores.append(
            shift_score
        )

        print(
            f"{index + 1:02d}/{len(good_samples)} "
            f"raw={raw_score:.2f} "
            f"shift={shift_score:.2f}"
        )


    labels = (
        [0] * len(good_samples)
        +
        [1] * len(defect_samples)
    )


    raw_scores = (
        good_raw_scores
        +
        defect_raw_scores
    )


    shift_scores = (
        good_shift_scores
        +
        defect_shift_scores
    )


    raw_auroc = calculate_auroc(
        labels,
        raw_scores
    )


    shift_auroc = calculate_auroc(
        labels,
        shift_scores
    )


    results[condition] = {
        "raw_auroc": raw_auroc,
        "shift_auroc": shift_auroc,
        "improvement": (
            shift_auroc
            -
            raw_auroc
        ),

        "raw_good_mean":
            np.mean(
                good_raw_scores
            ),

        "shift_good_mean":
            np.mean(
                good_shift_scores
            ),
    }


# ---------------------------------------------------------
# 11. Final table
# ---------------------------------------------------------

print("\n")
print("============================================================")
print("MULTI-SHIFT ROBUSTNESS RESULTS")
print("============================================================")

print(
    f"{'Condition':12s}"
    f"{'Raw AUROC':>12s}"
    f"{'Shift AUROC':>14s}"
    f"{'Improvement':>14s}"
)

print("-" * 52)


for condition, result in results.items():

    print(
        f"{condition:12s}"
        f"{result['raw_auroc']:12.4f}"
        f"{result['shift_auroc']:14.4f}"
        f"{result['improvement']:14.4f}"
    )