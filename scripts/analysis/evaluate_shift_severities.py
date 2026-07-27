"""
Evaluate DINO-NN and ShiftSplit under different shift severities.

Protocol:
- Shift only GOOD test images.
- Keep defective images clean.
- Use the same ShiftSplit parameters for every condition.
- Reset the random seed before every severity so stochastic noise
  experiments are reproducible and independent of evaluation order.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from baselines.dino_knn import DINONearestNeighbor
from data.datasets import MVTecBottleDataset
from data.shifts import (
    apply_blur,
    apply_brightness,
    apply_contrast,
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

MEMORY_PATH = Path("results/normal_memory.pt")

OUTPUT_PATH = Path(
    "results/tables/shift_severity_results.csv"
)


# ============================================================
# Severity grid
# ============================================================

SEVERITIES = {
    "brightness": [
        0.6,
        0.8,
        1.0,
        1.2,
        1.5,
        1.8,
    ],
    "contrast": [
        0.6,
        0.8,
        1.0,
        1.2,
        1.5,
        1.8,
    ],
    "blur": [
        0.5,
        1.0,
        2.0,
        3.0,
        4.0,
    ],
    "noise": [
        5,
        10,
        15,
        20,
        25,
        30,
    ],
}


# ============================================================
# Apply one domain shift
# ============================================================

def apply_shift(
    image,
    shift_type,
    severity,
):
    """
    Apply the requested corruption to a PIL image.
    """

    if shift_type == "brightness":
        return apply_brightness(
            image,
            factor=severity,
        )

    if shift_type == "contrast":
        return apply_contrast(
            image,
            factor=severity,
        )

    if shift_type == "blur":
        return apply_blur(
            image,
            radius=severity,
        )

    if shift_type == "noise":
        return apply_noise(
            image,
            std=severity,
        )

    raise ValueError(
        f"Unknown shift type: {shift_type}"
    )


# ============================================================
# Raw DINO-NN scoring
# ============================================================

def get_raw_result(
    image,
    extractor,
    detector,
):
    """
    Extract DINO patch features and calculate the raw
    nearest-normal anomaly score.

    Returns:
        residual_matrix:
            R with shape [256, 384]

        raw_image_score:
            maximum raw patch anomaly score
    """

    features = (
        extractor.extract_patch_features_from_image(
            image
        )
    )

    result = detector.score(
        features
    )

    patch_scores = result[
        "patch_scores"
    ]

    residuals = result[
        "residuals"
    ]

    raw_image_score = (
        patch_scores.max().item()
    )

    return (
        residuals,
        raw_image_score,
    )


# ============================================================
# ShiftSplit scoring
# ============================================================

def get_shiftsplit_score(
    residual_matrix,
    shiftsplit,
):
    """
    Decompose

        R ≈ L + S

    and use the strongest row of S as the image score.
    """

    result = shiftsplit.decompose(
        residual_matrix
    )

    sparse_component = result["S"]

    sparse_patch_scores = (
        torch.linalg.vector_norm(
            sparse_component,
            ord=2,
            dim=1,
        )
    )

    image_score = (
        sparse_patch_scores.max().item()
    )

    return image_score


# ============================================================
# Main experiment
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Initial reproducibility
    # --------------------------------------------------------

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


    # --------------------------------------------------------
    # 2. Dataset
    # --------------------------------------------------------

    dataset = MVTecBottleDataset()

    test_samples = (
        dataset.get_test_samples()
    )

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

    print(
        "Good images:",
        len(good_samples),
    )

    print(
        "Defective images:",
        len(defect_samples),
    )


    # --------------------------------------------------------
    # 3. DINO feature extractor
    # --------------------------------------------------------

    extractor = (
        DINOFeatureExtractor()
    )


    # --------------------------------------------------------
    # 4. Normal memory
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
    # 5. ShiftSplit
    # --------------------------------------------------------

    shiftsplit = ShiftSplit(
        lambda_low_rank=LAMBDA_LOW_RANK,
        lambda_sparse=LAMBDA_SPARSE,
        num_iterations=NUM_ITERATIONS,
    )


    # --------------------------------------------------------
    # 6. Calculate CLEAN defect scores ONCE
    # --------------------------------------------------------

    print()
    print(
        "============================================"
    )
    print(
        "EVALUATING CLEAN DEFECTS"
    )
    print(
        "============================================"
    )

    defect_raw_scores = []
    defect_shiftsplit_scores = []


    for index, sample in enumerate(
        defect_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")

        residuals, raw_score = (
            get_raw_result(
                image,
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

        defect_shiftsplit_scores.append(
            shiftsplit_score
        )

        print(
            f"{index + 1:02d}/"
            f"{len(defect_samples)} "
            f"{sample['defect_type']:15s} "
            f"raw={raw_score:.2f} "
            f"shift={shiftsplit_score:.2f}"
        )


    raw_defect_mean = float(
        np.mean(
            defect_raw_scores
        )
    )

    shiftsplit_defect_mean = float(
        np.mean(
            defect_shiftsplit_scores
        )
    )


    # --------------------------------------------------------
    # 7. Results go here
    # --------------------------------------------------------

    rows = []


    # --------------------------------------------------------
    # 8. Evaluate every shift severity
    # --------------------------------------------------------

    for shift_type, severities in (
        SEVERITIES.items()
    ):

        print()
        print(
            "============================================"
        )
        print(
            f"SHIFT TYPE: "
            f"{shift_type.upper()}"
        )
        print(
            "============================================"
        )


        for severity in severities:

            # =================================================
            # VERY IMPORTANT REPRODUCIBILITY FIX
            # =================================================
            #
            # Start every severity experiment from the
            # SAME random-number state.
            #
            # This especially matters for Gaussian noise.
            #
            # Noise std=5 must NOT change the random numbers
            # later used by noise std=20.
            #
            # Because our earlier verified noise experiment
            # started with seed 42, resetting here makes each
            # severity independently reproducible.
            # =================================================

            np.random.seed(SEED)


            print()
            print(
                f"Severity: {severity}"
            )


            good_raw_scores = []
            good_shiftsplit_scores = []


            # ------------------------------------------------
            # Shift every GOOD image
            # ------------------------------------------------

            for index, sample in enumerate(
                good_samples
            ):

                image = Image.open(
                    sample["image_path"]
                ).convert("RGB")


                shifted_image = (
                    apply_shift(
                        image,
                        shift_type,
                        severity,
                    )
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

                good_shiftsplit_scores.append(
                    shiftsplit_score
                )


                print(
                    f"{index + 1:02d}/"
                    f"{len(good_samples)} "
                    f"raw={raw_score:.2f} "
                    f"shift={shiftsplit_score:.2f}"
                )


            # ------------------------------------------------
            # 9. Labels
            # ------------------------------------------------
            #
            # 0 = normal
            # 1 = defect
            #

            labels = (
                [0] * len(
                    good_samples
                )
                +
                [1] * len(
                    defect_samples
                )
            )


            # ------------------------------------------------
            # 10. Raw detector AUROC
            # ------------------------------------------------

            raw_scores = (
                good_raw_scores
                +
                defect_raw_scores
            )

            raw_auroc = (
                calculate_auroc(
                    labels,
                    raw_scores,
                )
            )


            # ------------------------------------------------
            # 11. ShiftSplit AUROC
            # ------------------------------------------------

            shiftsplit_scores = (
                good_shiftsplit_scores
                +
                defect_shiftsplit_scores
            )

            shiftsplit_auroc = (
                calculate_auroc(
                    labels,
                    shiftsplit_scores,
                )
            )


            # ------------------------------------------------
            # 12. Difference
            # ------------------------------------------------

            delta_auroc = (
                shiftsplit_auroc
                -
                raw_auroc
            )


            raw_good_mean = float(
                np.mean(
                    good_raw_scores
                )
            )

            shiftsplit_good_mean = float(
                np.mean(
                    good_shiftsplit_scores
                )
            )


            # ------------------------------------------------
            # 13. Save one result row
            # ------------------------------------------------

            row = {
                "shift_type":
                    shift_type,

                "severity":
                    severity,

                "raw_auroc":
                    raw_auroc,

                "shiftsplit_auroc":
                    shiftsplit_auroc,

                "delta_auroc":
                    delta_auroc,

                "raw_good_mean":
                    raw_good_mean,

                "shiftsplit_good_mean":
                    shiftsplit_good_mean,

                "raw_defect_mean":
                    raw_defect_mean,

                "shiftsplit_defect_mean":
                    shiftsplit_defect_mean,
            }

            rows.append(
                row
            )


            print(
                f"Raw AUROC        = "
                f"{raw_auroc:.4f}"
            )

            print(
                f"ShiftSplit AUROC = "
                f"{shiftsplit_auroc:.4f}"
            )

            print(
                f"Difference       = "
                f"{delta_auroc:+.4f}"
            )


    # --------------------------------------------------------
    # 14. Convert results to table
    # --------------------------------------------------------

    results = pd.DataFrame(
        rows
    )


    # --------------------------------------------------------
    # 15. Save CSV
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )


    # --------------------------------------------------------
    # 16. Print final result table
    # --------------------------------------------------------

    print()
    print()
    print(
        "============================================================"
    )
    print(
        "SHIFT SEVERITY RESULTS"
    )
    print(
        "============================================================"
    )


    print(
        results[
            [
                "shift_type",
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


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    main()