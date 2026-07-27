from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from baselines.dino_knn import DINONearestNeighbor
from data.datasets import MVTecBottleDataset
from data.shifts import (
    apply_brightness,
    apply_contrast,
    apply_blur,
    apply_noise,
)
from models.dino_features import DINOFeatureExtractor
from models.shiftsplit import ShiftSplit


# ============================================================
# Settings
# ============================================================

SEED = 42

LAMBDA_LOW_RANK = 10.0
LAMBDA_SPARSE = 8.0
NUM_ITERATIONS = 20

MEMORY_PATH = Path(
    "results/normal_memory.pt"
)

OUTPUT_PATH = Path(
    "results/tables/false_positive_inflation.csv"
)


# We use the same fixed shift strengths
# as our earlier controlled experiment.
CONDITIONS = {
    "clean": None,
    "brightness": 1.5,
    "contrast": 1.5,
    "blur": 2.0,
    "noise": 20.0,
}


# ============================================================
# Apply shift
# ============================================================

def apply_shift(
    image,
    condition,
    severity,
):

    if condition == "clean":
        return image

    if condition == "brightness":
        return apply_brightness(
            image,
            factor=severity,
        )

    if condition == "contrast":
        return apply_contrast(
            image,
            factor=severity,
        )

    if condition == "blur":
        return apply_blur(
            image,
            radius=severity,
        )

    if condition == "noise":
        return apply_noise(
            image,
            std=severity,
        )

    raise ValueError(
        f"Unknown condition: {condition}"
    )


# ============================================================
# Top-5 mean
# ============================================================

def top5_mean(
    patch_scores,
):

    top_values = torch.topk(
        patch_scores,
        k=5,
    ).values

    return top_values.mean().item()


# ============================================================
# Get Raw and ShiftSplit scores
# ============================================================

def get_scores(
    image,
    extractor,
    detector,
    shiftsplit,
):

    features = (
        extractor.extract_patch_features_from_image(
            image
        )
    )

    raw_result = detector.score(
        features
    )

    raw_patch_scores = (
        raw_result["patch_scores"]
        .detach()
        .cpu()
    )

    residuals = raw_result[
        "residuals"
    ]

    split_result = shiftsplit.decompose(
        residuals
    )

    S = split_result["S"]

    split_patch_scores = (
        torch.linalg.vector_norm(
            S,
            ord=2,
            dim=1,
        )
    )

    raw_image_score = top5_mean(
        raw_patch_scores
    )

    split_image_score = top5_mean(
        split_patch_scores
    )

    return (
        raw_image_score,
        split_image_score,
    )


# ============================================================
# Threshold from clean normal scores
# ============================================================

def normal_quantile_threshold(
    scores,
    quantile=0.95,
):
    """
    Use only normal scores.

    Example:
    quantile = 0.95

    means approximately 95% of the clean-normal
    scores should lie below the threshold.
    """

    return float(
        np.quantile(
            scores,
            quantile
        )
    )


# ============================================================
# False-positive rate
# ============================================================

def calculate_fpr(
    normal_scores,
    threshold,
):

    normal_scores = np.asarray(
        normal_scores
    )

    false_positives = np.sum(
        normal_scores >= threshold
    )

    total_normals = len(
        normal_scores
    )

    return (
        false_positives
        /
        total_normals
    )


# ============================================================
# Main
# ============================================================

def main():

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            SEED
        )


    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = MVTecBottleDataset()

    samples = dataset.get_test_samples()

    good_samples = [
        sample
        for sample in samples
        if sample["label"] == 0
    ]


    print(
        "Good images:",
        len(good_samples)
    )


    # --------------------------------------------------------
    # DINO
    # --------------------------------------------------------

    extractor = DINOFeatureExtractor()


    # --------------------------------------------------------
    # Memory
    # --------------------------------------------------------

    memory = torch.load(
        MEMORY_PATH,
        map_location="cpu"
    )

    detector = DINONearestNeighbor(
        memory
    )


    # --------------------------------------------------------
    # ShiftSplit
    # --------------------------------------------------------

    shiftsplit = ShiftSplit(
        lambda_low_rank=LAMBDA_LOW_RANK,
        lambda_sparse=LAMBDA_SPARSE,
        num_iterations=NUM_ITERATIONS
    )


    # --------------------------------------------------------
    # 1. Calculate clean-normal scores
    # --------------------------------------------------------

    print()
    print(
        "============================================"
    )

    print(
        "CALCULATING CLEAN NORMAL SCORES"
    )

    print(
        "============================================"
    )


    clean_raw_scores = []
    clean_split_scores = []


    for index, sample in enumerate(
        good_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")

        raw_score, split_score = (
            get_scores(
                image,
                extractor,
                detector,
                shiftsplit
            )
        )

        clean_raw_scores.append(
            raw_score
        )

        clean_split_scores.append(
            split_score
        )

        print(
            f"{index + 1:02d}/"
            f"{len(good_samples)} "
            f"raw={raw_score:.2f} "
            f"shift={split_score:.2f}"
        )


    # --------------------------------------------------------
    # 2. Thresholds from clean normal data only
    # --------------------------------------------------------

    raw_threshold = normal_quantile_threshold(
        clean_raw_scores,
        quantile=0.95
    )

    split_threshold = normal_quantile_threshold(
        clean_split_scores,
        quantile=0.95
    )


    print()
    print(
        f"Raw threshold       = "
        f"{raw_threshold:.4f}"
    )

    print(
        f"ShiftSplit threshold = "
        f"{split_threshold:.4f}"
    )


    # --------------------------------------------------------
    # 3. Clean FPR
    # --------------------------------------------------------

    clean_raw_fpr = calculate_fpr(
        clean_raw_scores,
        raw_threshold
    )

    clean_split_fpr = calculate_fpr(
        clean_split_scores,
        split_threshold
    )


    rows = []


    # --------------------------------------------------------
    # 4. Evaluate each shifted-normal condition
    # --------------------------------------------------------

    for condition, severity in CONDITIONS.items():

        np.random.seed(SEED)

        condition_raw_scores = []
        condition_split_scores = []


        print()
        print(
            "============================================"
        )

        print(
            f"CONDITION: {condition.upper()}"
        )

        print(
            "============================================"
        )


        for index, sample in enumerate(
            good_samples
        ):

            image = Image.open(
                sample["image_path"]
            ).convert("RGB")


            shifted_image = apply_shift(
                image,
                condition,
                severity
            )


            raw_score, split_score = (
                get_scores(
                    shifted_image,
                    extractor,
                    detector,
                    shiftsplit
                )
            )


            condition_raw_scores.append(
                raw_score
            )

            condition_split_scores.append(
                split_score
            )


            print(
                f"{index + 1:02d}/"
                f"{len(good_samples)} "
                f"raw={raw_score:.2f} "
                f"shift={split_score:.2f}"
            )


        # ----------------------------------------------------
        # FPR
        # ----------------------------------------------------

        raw_fpr = calculate_fpr(
            condition_raw_scores,
            raw_threshold
        )

        split_fpr = calculate_fpr(
            condition_split_scores,
            split_threshold
        )


        # ----------------------------------------------------
        # False Positive Inflation
        # ----------------------------------------------------

        epsilon = 1e-8

        raw_fpi = (
            raw_fpr + epsilon
        ) / (
            clean_raw_fpr + epsilon
        )

        split_fpi = (
            split_fpr + epsilon
        ) / (
            clean_split_fpr + epsilon
        )


        rows.append(
            {
                "condition":
                    condition,

                "severity":
                    severity,

                "raw_threshold":
                    raw_threshold,

                "shiftsplit_threshold":
                    split_threshold,

                "raw_fpr":
                    raw_fpr,

                "shiftsplit_fpr":
                    split_fpr,

                "raw_fpi":
                    raw_fpi,

                "shiftsplit_fpi":
                    split_fpi,
            }
        )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    results = pd.DataFrame(
        rows
    )


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    results.to_csv(
        OUTPUT_PATH,
        index=False
    )


    # --------------------------------------------------------
    # Final table
    # --------------------------------------------------------

    print()
    print()
    print(
        "============================================================"
    )

    print(
        "FALSE POSITIVE INFLATION RESULTS"
    )

    print(
        "============================================================"
    )


    print(
        results[
            [
                "condition",
                "raw_fpr",
                "shiftsplit_fpr",
                "raw_fpi",
                "shiftsplit_fpi",
            ]
        ].to_string(
            index=False
        )
    )


    print()
    print(
        "Results saved to:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()