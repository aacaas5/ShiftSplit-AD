from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from baselines.dino_knn import DINONearestNeighbor
from data.datasets import MVTecDataset
from data.shifts import apply_noise
from evaluation.metrics import calculate_auroc
from models.dino_features import DINOFeatureExtractor
from models.shiftsplit import ShiftSplit


# ============================================================
# Settings
# ============================================================

CATEGORIES = [
    "bottle",
    "cable",
    "hazelnut",
    "metal_nut",
    "wood",
]

SEED = 42
NOISE_STD = 20

LAMBDA_LOW_RANK = 10.0
LAMBDA_SPARSE = 8.0
NUM_ITERATIONS = 20

MEMORY_DIR = Path(
    "results/memory_banks"
)

OUTPUT_PATH = Path(
    "results/tables/multicategory_shiftsplit_results.csv"
)


# ============================================================
# Image score
# ============================================================

def top5_mean(
    patch_scores,
):
    """
    Average the five largest patch scores.
    """

    top_values = torch.topk(
        patch_scores,
        k=5,
    ).values

    return top_values.mean().item()


# ============================================================
# Raw + ShiftSplit scores
# ============================================================

def get_scores(
    image,
    extractor,
    detector,
    shiftsplit,
):
    """
    Return:

        raw image score
        ShiftSplit image score
    """

    features = (
        extractor.extract_patch_features_from_image(
            image
        )
    )


    # --------------------------------------------------------
    # Raw DINO-NN
    # --------------------------------------------------------

    result = detector.score(
        features
    )

    raw_patch_scores = (
        result[
            "patch_scores"
        ]
        .detach()
        .cpu()
    )

    raw_score = top5_mean(
        raw_patch_scores
    )


    # --------------------------------------------------------
    # Residual matrix R
    # --------------------------------------------------------

    R = result[
        "residuals"
    ]


    # --------------------------------------------------------
    # ShiftSplit
    # --------------------------------------------------------

    split = shiftsplit.decompose(
        R
    )

    S = split[
        "S"
    ]


    split_patch_scores = (
        torch.linalg.vector_norm(
            S,
            ord=2,
            dim=1,
        )
    )


    split_score = top5_mean(
        split_patch_scores
    )


    return (
        raw_score,
        split_score,
    )


# ============================================================
# Evaluate one category
# ============================================================

def evaluate_category(
    category,
    extractor,
):
    """
    Evaluate clean and noisy normal images
    against clean defects for one MVTec category.
    """

    print()
    print()
    print(
        "============================================================"
    )

    print(
        f"CATEGORY: {category.upper()}"
    )

    print(
        "============================================================"
    )


    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = MVTecDataset(
        root="datasets/mvtec",
        category=category,
    )

    samples = (
        dataset.get_test_samples()
    )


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
        "Good test images:",
        len(good_samples)
    )

    print(
        "Defective test images:",
        len(defect_samples)
    )


    # --------------------------------------------------------
    # Load category memory
    # --------------------------------------------------------

    memory_path = (
        MEMORY_DIR
        /
        f"{category}.pt"
    )


    if not memory_path.exists():

        raise FileNotFoundError(
            f"Missing memory bank: "
            f"{memory_path}"
        )


    memory = torch.load(
        memory_path,
        map_location="cpu",
    )


    print(
        "Memory shape:",
        tuple(
            memory.shape
        )
    )


    detector = DINONearestNeighbor(
        memory
    )


    shiftsplit = ShiftSplit(
        lambda_low_rank=LAMBDA_LOW_RANK,
        lambda_sparse=LAMBDA_SPARSE,
        num_iterations=NUM_ITERATIONS,
    )


    # --------------------------------------------------------
    # Defects stay clean in this controlled protocol
    # --------------------------------------------------------

    defect_raw_scores = []

    defect_split_scores = []


    print()
    print(
        "Evaluating clean defects..."
    )


    for index, sample in enumerate(
        defect_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")


        raw_score, split_score = (
            get_scores(
                image,
                extractor,
                detector,
                shiftsplit,
            )
        )


        defect_raw_scores.append(
            raw_score
        )

        defect_split_scores.append(
            split_score
        )


        print(
            f"{index + 1:03d}/"
            f"{len(defect_samples)}"
        )


    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    labels = (
        [0] * len(good_samples)
        +
        [1] * len(defect_samples)
    )


    rows = []


    # ========================================================
    # CLEAN NORMALS
    # ========================================================

    clean_raw_good = []

    clean_split_good = []


    print()
    print(
        "Evaluating clean normals..."
    )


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
                shiftsplit,
            )
        )


        clean_raw_good.append(
            raw_score
        )

        clean_split_good.append(
            split_score
        )


        print(
            f"{index + 1:03d}/"
            f"{len(good_samples)}"
        )


    clean_raw_auroc = calculate_auroc(
        labels,
        clean_raw_good
        +
        defect_raw_scores,
    )


    clean_split_auroc = (
        calculate_auroc(
            labels,
            clean_split_good
            +
            defect_split_scores,
        )
    )


    rows.append(
        {
            "category":
                category,

            "condition":
                "clean",

            "raw_auroc":
                clean_raw_auroc,

            "shiftsplit_auroc":
                clean_split_auroc,

            "delta_auroc":
                (
                    clean_split_auroc
                    -
                    clean_raw_auroc
                ),
        }
    )


    # ========================================================
    # NOISY NORMALS
    # ========================================================

    np.random.seed(
        SEED
    )


    noisy_raw_good = []

    noisy_split_good = []


    print()
    print(
        f"Evaluating noisy normals "
        f"(std={NOISE_STD})..."
    )


    for index, sample in enumerate(
        good_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")


        noisy_image = apply_noise(
            image,
            std=NOISE_STD,
        )


        raw_score, split_score = (
            get_scores(
                noisy_image,
                extractor,
                detector,
                shiftsplit,
            )
        )


        noisy_raw_good.append(
            raw_score
        )

        noisy_split_good.append(
            split_score
        )


        print(
            f"{index + 1:03d}/"
            f"{len(good_samples)}"
        )


    noise_raw_auroc = calculate_auroc(
        labels,
        noisy_raw_good
        +
        defect_raw_scores,
    )


    noise_split_auroc = (
        calculate_auroc(
            labels,
            noisy_split_good
            +
            defect_split_scores,
        )
    )


    rows.append(
        {
            "category":
                category,

            "condition":
                "noise",

            "raw_auroc":
                noise_raw_auroc,

            "shiftsplit_auroc":
                noise_split_auroc,

            "delta_auroc":
                (
                    noise_split_auroc
                    -
                    noise_raw_auroc
                ),
        }
    )


    # --------------------------------------------------------
    # Print category result
    # --------------------------------------------------------

    print()
    print(
        f"CLEAN"
    )

    print(
        f"Raw        = "
        f"{clean_raw_auroc:.4f}"
    )

    print(
        f"ShiftSplit = "
        f"{clean_split_auroc:.4f}"
    )


    print()
    print(
        f"NOISE"
    )

    print(
        f"Raw        = "
        f"{noise_raw_auroc:.4f}"
    )

    print(
        f"ShiftSplit = "
        f"{noise_split_auroc:.4f}"
    )


    return rows


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------

    np.random.seed(
        SEED
    )

    torch.manual_seed(
        SEED
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            SEED
        )


    # --------------------------------------------------------
    # Load DINO only once
    # --------------------------------------------------------

    extractor = (
        DINOFeatureExtractor()
    )


    # --------------------------------------------------------
    # Evaluate categories
    # --------------------------------------------------------

    all_rows = []


    for category in CATEGORIES:

        category_rows = (
            evaluate_category(
                category,
                extractor,
            )
        )

        all_rows.extend(
            category_rows
        )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    results = pd.DataFrame(
        all_rows
    )


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )


    # --------------------------------------------------------
    # Mean results
    # --------------------------------------------------------

    summary = (
        results
        .groupby(
            "condition"
        )
        .agg(
            raw_mean_auroc=(
                "raw_auroc",
                "mean"
            ),

            shiftsplit_mean_auroc=(
                "shiftsplit_auroc",
                "mean"
            ),

            mean_delta=(
                "delta_auroc",
                "mean"
            ),
        )
        .reset_index()
    )


    # --------------------------------------------------------
    # Final tables
    # --------------------------------------------------------

    print()
    print()
    print(
        "============================================================"
    )

    print(
        "MULTI-CATEGORY RESULTS"
    )

    print(
        "============================================================"
    )


    print(
        results.to_string(
            index=False
        )
    )


    print()
    print(
        "============================================================"
    )

    print(
        "AVERAGE ACROSS CATEGORIES"
    )

    print(
        "============================================================"
    )


    print(
        summary.to_string(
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