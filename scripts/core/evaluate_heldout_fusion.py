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
# SETTINGS
# ============================================================

CATEGORIES = [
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

# Locked using Bottle development experiment
FUSION_ALPHA = 0.75

MEMORY_DIR = Path(
    "results/memory_banks"
)

OUTPUT_PATH = Path(
    "results/tables/heldout_fusion_results.csv"
)


# ============================================================
# TOP-5 IMAGE SCORE
# ============================================================

def top5_mean(patch_scores):

    values = torch.topk(
        patch_scores,
        k=5,
    ).values

    return values.mean().item()


# ============================================================
# ROW NORMS
# ============================================================

def row_norms(matrix):

    return torch.linalg.vector_norm(
        matrix,
        ord=2,
        dim=1,
    )


# ============================================================
# SCORE ONE IMAGE
# ============================================================

def score_image(
    image,
    extractor,
    detector,
    shiftsplit,
):

    # --------------------------------------------------------
    # DINO features
    # --------------------------------------------------------

    features = (
        extractor.extract_patch_features_from_image(
            image
        )
    )


    # --------------------------------------------------------
    # Normal-memory residual
    # --------------------------------------------------------

    result = detector.score(
        features
    )

    R = result["residuals"]


    # --------------------------------------------------------
    # ShiftSplit
    # --------------------------------------------------------

    decomposition = (
        shiftsplit.decompose(
            R
        )
    )

    L = decomposition["L"]
    S = decomposition["S"]


    # --------------------------------------------------------
    # Patch scores
    # --------------------------------------------------------

    R_scores = row_norms(R)
    L_scores = row_norms(L)
    S_scores = row_norms(S)


    # --------------------------------------------------------
    # Fusion
    #
    # alpha = 0.75
    #
    # 75% sparse information
    # 25% low-rank information
    # --------------------------------------------------------

    fusion_scores = (
        FUSION_ALPHA
        *
        S_scores
        +
        (
            1.0
            -
            FUSION_ALPHA
        )
        *
        L_scores
    )


    return {
        "raw":
            top5_mean(
                R_scores
            ),

        "S_only":
            top5_mean(
                S_scores
            ),

        "fusion_0.75":
            top5_mean(
                fusion_scores
            ),
    }


# ============================================================
# SCORE SAMPLE SET
# ============================================================

def score_samples(
    samples,
    extractor,
    detector,
    shiftsplit,
    add_noise=False,
):

    all_scores = {
        "raw": [],
        "S_only": [],
        "fusion_0.75": [],
    }


    for index, sample in enumerate(
        samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")


        if add_noise:

            image = apply_noise(
                image,
                std=NOISE_STD,
            )


        scores = score_image(
            image,
            extractor,
            detector,
            shiftsplit,
        )


        for method in all_scores:

            all_scores[
                method
            ].append(
                scores[
                    method
                ]
            )


        print(
            f"{index + 1:03d}/"
            f"{len(samples)}"
        )


    return all_scores


# ============================================================
# EVALUATE ONE CATEGORY
# ============================================================

def evaluate_category(
    category,
    extractor,
):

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
        "Good:",
        len(good_samples)
    )

    print(
        "Defects:",
        len(defect_samples)
    )


    # --------------------------------------------------------
    # Memory
    # --------------------------------------------------------

    memory_path = (
        MEMORY_DIR
        /
        f"{category}.pt"
    )


    memory = torch.load(
        memory_path,
        map_location="cpu",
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
    # Defects
    #
    # Keep clean in this controlled experiment.
    # --------------------------------------------------------

    print()
    print(
        "Scoring clean defects..."
    )


    defect_scores = score_samples(
        defect_samples,
        extractor,
        detector,
        shiftsplit,
        add_noise=False,
    )


    rows = []


    # ========================================================
    # CLEAN NORMALS
    # ========================================================

    print()
    print(
        "Scoring clean normals..."
    )


    clean_good_scores = score_samples(
        good_samples,
        extractor,
        detector,
        shiftsplit,
        add_noise=False,
    )


    labels = (
        [0] * len(good_samples)
        +
        [1] * len(defect_samples)
    )


    for method in [
        "raw",
        "S_only",
        "fusion_0.75",
    ]:

        scores = (
            clean_good_scores[
                method
            ]
            +
            defect_scores[
                method
            ]
        )


        auroc = calculate_auroc(
            labels,
            scores,
        )


        rows.append(
            {
                "category":
                    category,

                "condition":
                    "clean",

                "method":
                    method,

                "auroc":
                    auroc,
            }
        )


    # ========================================================
    # NOISY NORMALS
    # ========================================================

    np.random.seed(
        SEED
    )


    print()
    print(
        f"Scoring noisy normals "
        f"(std={NOISE_STD})..."
    )


    noisy_good_scores = score_samples(
        good_samples,
        extractor,
        detector,
        shiftsplit,
        add_noise=True,
    )


    for method in [
        "raw",
        "S_only",
        "fusion_0.75",
    ]:

        scores = (
            noisy_good_scores[
                method
            ]
            +
            defect_scores[
                method
            ]
        )


        auroc = calculate_auroc(
            labels,
            scores,
        )


        rows.append(
            {
                "category":
                    category,

                "condition":
                    "noise",

                "method":
                    method,

                "auroc":
                    auroc,
            }
        )


    return rows


# ============================================================
# MAIN
# ============================================================

def main():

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
    # Load DINO once
    # --------------------------------------------------------

    extractor = (
        DINOFeatureExtractor()
    )


    all_rows = []


    # --------------------------------------------------------
    # Held-out categories
    # --------------------------------------------------------

    for category in CATEGORIES:

        rows = evaluate_category(
            category,
            extractor,
        )

        all_rows.extend(
            rows
        )


    # --------------------------------------------------------
    # Results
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


    print()
    print()
    print(
        "============================================================"
    )

    print(
        "HELD-OUT FUSION RESULTS"
    )

    print(
        "============================================================"
    )


    print(
        results.to_string(
            index=False
        )
    )


    # --------------------------------------------------------
    # Average across held-out categories
    # --------------------------------------------------------

    summary = (
        results
        .groupby(
            [
                "condition",
                "method",
            ]
        )
        .agg(
            mean_auroc=(
                "auroc",
                "mean"
            )
        )
        .reset_index()
    )


    print()
    print(
        "============================================================"
    )

    print(
        "HELD-OUT MEAN RESULTS"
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
        "Saved to:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()