from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from baselines.dino_knn import DINONearestNeighbor
from data.datasets import MVTecBottleDataset
from data.shifts import apply_noise
from evaluation.metrics import calculate_auroc
from models.dino_features import DINOFeatureExtractor
from models.shiftsplit import ShiftSplit


# ============================================================
# Experiment settings
# ============================================================

SEEDS = [
    0,
    1,
    2,
    3,
    4,
    42,
    123,
    2026,
]

NOISE_LEVELS = [
    10,
    20,
    30,
]

LAMBDA_LOW_RANK = 10.0
LAMBDA_SPARSE = 8.0
NUM_ITERATIONS = 20

MEMORY_PATH = Path(
    "results/normal_memory.pt"
)

DETAIL_OUTPUT_PATH = Path(
    "results/tables/noise_seed_stability_details.csv"
)

SUMMARY_OUTPUT_PATH = Path(
    "results/tables/noise_seed_stability.csv"
)


# ============================================================
# Raw DINO-NN result
# ============================================================

def get_raw_result(
    image,
    extractor,
    detector,
):
    """
    Extract DINO patch features.

    Then compare every test patch against the normal memory bank.

    Returns:
        residuals:
            R matrix with shape [256, 384]

        raw_score:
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

    residuals = result[
        "residuals"
    ]

    patch_scores = result[
        "patch_scores"
    ]

    raw_score = (
        patch_scores
        .max()
        .item()
    )

    return residuals, raw_score


# ============================================================
# ShiftSplit score
# ============================================================

def get_shiftsplit_score(
    residuals,
    shiftsplit,
):
    """
    Decompose:

        R ≈ L + S

    Then calculate the L2 norm of every row of S.

    The largest sparse-row score becomes the image score.
    """

    result = shiftsplit.decompose(
        residuals
    )

    sparse_component = result[
        "S"
    ]

    sparse_patch_scores = (
        torch.linalg.vector_norm(
            sparse_component,
            ord=2,
            dim=1,
        )
    )

    shiftsplit_score = (
        sparse_patch_scores
        .max()
        .item()
    )

    return shiftsplit_score


# ============================================================
# Main experiment
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Load dataset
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
        len(good_samples)
    )

    print(
        "Defective images:",
        len(defect_samples)
    )


    # --------------------------------------------------------
    # 2. Load DINO once
    # --------------------------------------------------------

    extractor = (
        DINOFeatureExtractor()
    )


    # --------------------------------------------------------
    # 3. Load normal memory bank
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
    # 4. Create ShiftSplit once
    # --------------------------------------------------------

    shiftsplit = ShiftSplit(
        lambda_low_rank=LAMBDA_LOW_RANK,
        lambda_sparse=LAMBDA_SPARSE,
        num_iterations=NUM_ITERATIONS,
    )


    # --------------------------------------------------------
    # 5. Evaluate clean defects once
    # --------------------------------------------------------
    #
    # In this controlled experiment:
    #
    # shifted normals vs clean defects
    #
    # Therefore defect scores do not change between seeds.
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
    defect_shift_scores = []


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

        shift_score = (
            get_shiftsplit_score(
                residuals,
                shiftsplit,
            )
        )

        defect_raw_scores.append(
            raw_score
        )

        defect_shift_scores.append(
            shift_score
        )

        print(
            f"{index + 1:02d}/"
            f"{len(defect_samples)} "
            f"raw={raw_score:.2f} "
            f"shift={shift_score:.2f}"
        )


    # --------------------------------------------------------
    # 6. Create labels once
    # --------------------------------------------------------

    labels = (
        [0] * len(good_samples)
        +
        [1] * len(defect_samples)
    )


    # --------------------------------------------------------
    # 7. Detailed results
    # --------------------------------------------------------

    detail_rows = []


    # --------------------------------------------------------
    # 8. Test each noise level
    # --------------------------------------------------------

    for noise_std in NOISE_LEVELS:

        print()
        print()
        print(
            "============================================"
        )

        print(
            f"NOISE STD = {noise_std}"
        )

        print(
            "============================================"
        )


        # ----------------------------------------------------
        # 9. Test each random seed
        # ----------------------------------------------------

        for seed in SEEDS:

            print()
            print(
                f"Seed = {seed}"
            )


            # ------------------------------------------------
            # Important:
            #
            # reset NumPy before generating noise for this seed
            # ------------------------------------------------

            np.random.seed(
                seed
            )


            good_raw_scores = []
            good_shift_scores = []


            # ------------------------------------------------
            # Generate noisy normal images
            # ------------------------------------------------

            for index, sample in enumerate(
                good_samples
            ):

                image = Image.open(
                    sample["image_path"]
                ).convert("RGB")


                noisy_image = apply_noise(
                    image,
                    std=noise_std,
                )


                residuals, raw_score = (
                    get_raw_result(
                        noisy_image,
                        extractor,
                        detector,
                    )
                )


                shift_score = (
                    get_shiftsplit_score(
                        residuals,
                        shiftsplit,
                    )
                )


                good_raw_scores.append(
                    raw_score
                )

                good_shift_scores.append(
                    shift_score
                )


                print(
                    f"{index + 1:02d}/"
                    f"{len(good_samples)} "
                    f"raw={raw_score:.2f} "
                    f"shift={shift_score:.2f}"
                )


            # ------------------------------------------------
            # 10. Raw AUROC
            # ------------------------------------------------

            raw_scores = (
                good_raw_scores
                +
                defect_raw_scores
            )

            raw_auroc = calculate_auroc(
                labels,
                raw_scores,
            )


            # ------------------------------------------------
            # 11. ShiftSplit AUROC
            # ------------------------------------------------

            shiftsplit_scores = (
                good_shift_scores
                +
                defect_shift_scores
            )

            shiftsplit_auroc = (
                calculate_auroc(
                    labels,
                    shiftsplit_scores,
                )
            )


            delta_auroc = (
                shiftsplit_auroc
                -
                raw_auroc
            )


            detail_rows.append(
                {
                    "noise_std":
                        noise_std,

                    "seed":
                        seed,

                    "raw_auroc":
                        raw_auroc,

                    "shiftsplit_auroc":
                        shiftsplit_auroc,

                    "delta_auroc":
                        delta_auroc,
                }
            )


            print()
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
    # 12. Convert all seed results into DataFrame
    # --------------------------------------------------------

    detail_df = pd.DataFrame(
        detail_rows
    )


    # --------------------------------------------------------
    # 13. Calculate mean and standard deviation
    # --------------------------------------------------------

    summary_df = (
        detail_df
        .groupby(
            "noise_std"
        )
        .agg(
            num_seeds=(
                "seed",
                "count"
            ),

            raw_mean_auroc=(
                "raw_auroc",
                "mean"
            ),

            raw_std_auroc=(
                "raw_auroc",
                "std"
            ),

            shiftsplit_mean_auroc=(
                "shiftsplit_auroc",
                "mean"
            ),

            shiftsplit_std_auroc=(
                "shiftsplit_auroc",
                "std"
            ),

            mean_improvement=(
                "delta_auroc",
                "mean"
            ),
        )
        .reset_index()
    )


    # --------------------------------------------------------
    # 14. Save result files
    # --------------------------------------------------------

    DETAIL_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    detail_df.to_csv(
        DETAIL_OUTPUT_PATH,
        index=False,
    )


    summary_df.to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False,
    )


    # --------------------------------------------------------
    # 15. Print final summary
    # --------------------------------------------------------

    print()
    print()
    print(
        "============================================================"
    )

    print(
        "NOISE SEED STABILITY SUMMARY"
    )

    print(
        "============================================================"
    )


    print(
        summary_df.to_string(
            index=False
        )
    )


    print()
    print(
        "Detailed results saved to:"
    )

    print(
        DETAIL_OUTPUT_PATH
    )


    print()
    print(
        "Summary saved to:"
    )

    print(
        SUMMARY_OUTPUT_PATH
    )


# ============================================================
# Run script
# ============================================================

if __name__ == "__main__":
    main()