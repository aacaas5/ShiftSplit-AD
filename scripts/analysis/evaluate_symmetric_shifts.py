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
from evaluation.metrics import calculate_auroc
from models.dino_features import DINOFeatureExtractor
from models.shiftsplit import ShiftSplit


# ============================================================
# Experiment settings
# ============================================================

SEED = 42

LAMBDA_LOW_RANK = 10.0
LAMBDA_SPARSE = 8.0
NUM_ITERATIONS = 20

MEMORY_PATH = Path(
    "results/normal_memory.pt"
)

OUTPUT_PATH = Path(
    "results/tables/symmetric_shift_results.csv"
)


# ============================================================
# Shift conditions
# ============================================================
#
# These match the fixed severities we used earlier.
#
# clean      = no change
# brightness = factor 1.5
# contrast   = factor 1.5
# blur       = radius 2
# noise      = std 20
#

CONDITIONS = {
    "clean": None,
    "brightness": 1.5,
    "contrast": 1.5,
    "blur": 2.0,
    "noise": 20.0,
}


# ============================================================
# Apply one shift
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
# Raw DINO-NN score
# ============================================================

def get_raw_result(
    image,
    extractor,
    detector,
):

    features = (
        extractor.extract_patch_features_from_image(
            image
        )
    )

    result = detector.score(
        features
    )

    residuals = result[
        "residuals"
    ]

    patch_scores = result[
        "patch_scores"
    ]

    raw_score = (
        patch_scores.max().item()
    )

    return (
        residuals,
        raw_score,
    )


# ============================================================
# ShiftSplit score
# ============================================================

def get_shiftsplit_score(
    residuals,
    shiftsplit,
):

    result = shiftsplit.decompose(
        residuals
    )

    S = result["S"]

    sparse_patch_scores = (
        torch.linalg.vector_norm(
            S,
            ord=2,
            dim=1,
        )
    )

    image_score = (
        sparse_patch_scores
        .max()
        .item()
    )

    return image_score


# ============================================================
# Evaluate one condition
# ============================================================

def evaluate_condition(
    condition,
    severity,
    good_samples,
    defect_samples,
    extractor,
    detector,
    shiftsplit,
):

    # --------------------------------------------------------
    # Reset random seed.
    #
    # Especially important for Gaussian noise.
    # --------------------------------------------------------

    np.random.seed(SEED)


    good_raw_scores = []
    good_shift_scores = []

    defect_raw_scores = []
    defect_shift_scores = []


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


    # ========================================================
    # GOOD images
    # ========================================================

    print("\nGOOD IMAGES")


    for index, sample in enumerate(
        good_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")


        shifted_image = apply_shift(
            image,
            condition,
            severity,
        )


        residuals, raw_score = (
            get_raw_result(
                shifted_image,
                extractor,
                detector,
            )
        )


        shiftsplit_score = (
            get_shiftsplit_score(
                residuals,
                shiftsplit,
            )
        )


        good_raw_scores.append(
            raw_score
        )

        good_shift_scores.append(
            shiftsplit_score
        )


        print(
            f"{index + 1:02d}/"
            f"{len(good_samples)} "
            f"raw={raw_score:.2f} "
            f"shift={shiftsplit_score:.2f}"
        )


    # ========================================================
    # DEFECTIVE images
    # ========================================================

    print("\nDEFECTIVE IMAGES")


    for index, sample in enumerate(
        defect_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")


        shifted_image = apply_shift(
            image,
            condition,
            severity,
        )


        residuals, raw_score = (
            get_raw_result(
                shifted_image,
                extractor,
                detector,
            )
        )


        shiftsplit_score = (
            get_shiftsplit_score(
                residuals,
                shiftsplit,
            )
        )


        defect_raw_scores.append(
            raw_score
        )

        defect_shift_scores.append(
            shiftsplit_score
        )


        print(
            f"{index + 1:02d}/"
            f"{len(defect_samples)} "
            f"{sample['defect_type']:15s} "
            f"raw={raw_score:.2f} "
            f"shift={shiftsplit_score:.2f}"
        )


    # ========================================================
    # AUROC
    # ========================================================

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


    shiftsplit_scores = (
        good_shift_scores
        +
        defect_shift_scores
    )


    raw_auroc = calculate_auroc(
        labels,
        raw_scores,
    )


    shiftsplit_auroc = (
        calculate_auroc(
            labels,
            shiftsplit_scores,
        )
    )


    delta = (
        shiftsplit_auroc
        -
        raw_auroc
    )


    return {
        "condition":
            condition,

        "severity":
            severity,

        "raw_auroc":
            raw_auroc,

        "shiftsplit_auroc":
            shiftsplit_auroc,

        "delta_auroc":
            delta,

        "raw_good_mean":
            float(
                np.mean(
                    good_raw_scores
                )
            ),

        "raw_defect_mean":
            float(
                np.mean(
                    defect_raw_scores
                )
            ),

        "shiftsplit_good_mean":
            float(
                np.mean(
                    good_shift_scores
                )
            ),

        "shiftsplit_defect_mean":
            float(
                np.mean(
                    defect_shift_scores
                )
            ),
    }


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------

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


    defect_samples = [
        sample
        for sample in samples
        if sample["label"] == 1
    ]


    print(
        "Good images:",
        len(good_samples)
    )

    print(
        "Defective images:",
        len(defect_samples)
    )


    # --------------------------------------------------------
    # DINO
    # --------------------------------------------------------

    extractor = (
        DINOFeatureExtractor()
    )


    # --------------------------------------------------------
    # Normal memory
    # --------------------------------------------------------

    memory = torch.load(
        MEMORY_PATH,
        map_location="cpu",
    )


    detector = (
        DINONearestNeighbor(
            memory
        )
    )


    # --------------------------------------------------------
    # ShiftSplit
    # --------------------------------------------------------

    shiftsplit = ShiftSplit(
        lambda_low_rank=LAMBDA_LOW_RANK,
        lambda_sparse=LAMBDA_SPARSE,
        num_iterations=NUM_ITERATIONS,
    )


    # --------------------------------------------------------
    # Evaluate all conditions
    # --------------------------------------------------------

    rows = []


    for condition, severity in (
        CONDITIONS.items()
    ):

        result = evaluate_condition(
            condition,
            severity,
            good_samples,
            defect_samples,
            extractor,
            detector,
            shiftsplit,
        )

        rows.append(
            result
        )


        print()
        print(
            f"Raw AUROC        = "
            f"{result['raw_auroc']:.4f}"
        )

        print(
            f"ShiftSplit AUROC = "
            f"{result['shiftsplit_auroc']:.4f}"
        )

        print(
            f"Difference       = "
            f"{result['delta_auroc']:+.4f}"
        )


    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    df = pd.DataFrame(
        rows
    )


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    df.to_csv(
        OUTPUT_PATH,
        index=False,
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
        "SYMMETRIC SHIFT RESULTS"
    )

    print(
        "============================================================"
    )


    print(
        df[
            [
                "condition",
                "severity",
                "raw_auroc",
                "shiftsplit_auroc",
                "delta_auroc",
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