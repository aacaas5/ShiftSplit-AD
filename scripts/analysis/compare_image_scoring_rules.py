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
# Settings
# ============================================================

SEED = 42
NOISE_STD = 20

LAMBDA_LOW_RANK = 10.0
LAMBDA_SPARSE = 8.0
NUM_ITERATIONS = 20

MEMORY_PATH = Path(
    "results/normal_memory.pt"
)

OUTPUT_PATH = Path(
    "results/tables/image_scoring_comparison.csv"
)


# ============================================================
# Image scoring rules
# ============================================================

def max_score(patch_scores):
    return patch_scores.max().item()


def top_k_mean(patch_scores, k):
    values = torch.topk(
        patch_scores,
        k=k
    ).values

    return values.mean().item()


def percentile_score(
    patch_scores,
    percentile
):
    values = (
        patch_scores
        .detach()
        .cpu()
        .numpy()
    )

    return float(
        np.percentile(
            values,
            percentile
        )
    )


def calculate_all_scores(
    patch_scores
):
    return {
        "max":
            max_score(
                patch_scores
            ),

        "top3_mean":
            top_k_mean(
                patch_scores,
                3
            ),

        "top5_mean":
            top_k_mean(
                patch_scores,
                5
            ),

        "top10_mean":
            top_k_mean(
                patch_scores,
                10
            ),

        "p95":
            percentile_score(
                patch_scores,
                95
            ),

        "p99":
            percentile_score(
                patch_scores,
                99
            ),
    }


# ============================================================
# Raw + ShiftSplit patch scores
# ============================================================

def get_patch_scores(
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
        raw_result[
            "patch_scores"
        ]
        .detach()
        .cpu()
    )

    residuals = raw_result[
        "residuals"
    ]

    split_result = shiftsplit.decompose(
        residuals
    )

    sparse_component = split_result[
        "S"
    ]

    shiftsplit_patch_scores = (
        torch.linalg.vector_norm(
            sparse_component,
            ord=2,
            dim=1
        )
        .detach()
        .cpu()
    )

    return (
        raw_patch_scores,
        shiftsplit_patch_scores
    )


# ============================================================
# Evaluate one condition
# ============================================================

def evaluate_condition(
    condition,
    good_samples,
    defect_samples,
    extractor,
    detector,
    shiftsplit,
):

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

    np.random.seed(SEED)

    good_raw_scores = []
    good_split_scores = []

    defect_raw_scores = []
    defect_split_scores = []


    # --------------------------------------------------------
    # GOOD IMAGES
    # --------------------------------------------------------

    for index, sample in enumerate(
        good_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")

        if condition == "noise":
            image = apply_noise(
                image,
                std=NOISE_STD
            )

        raw_patch_scores, split_patch_scores = (
            get_patch_scores(
                image,
                extractor,
                detector,
                shiftsplit
            )
        )

        good_raw_scores.append(
            calculate_all_scores(
                raw_patch_scores
            )
        )

        good_split_scores.append(
            calculate_all_scores(
                split_patch_scores
            )
        )

        print(
            f"GOOD "
            f"{index + 1:02d}/"
            f"{len(good_samples)}"
        )


    # --------------------------------------------------------
    # DEFECT IMAGES
    # --------------------------------------------------------

    for index, sample in enumerate(
        defect_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")

        raw_patch_scores, split_patch_scores = (
            get_patch_scores(
                image,
                extractor,
                detector,
                shiftsplit
            )
        )

        defect_raw_scores.append(
            calculate_all_scores(
                raw_patch_scores
            )
        )

        defect_split_scores.append(
            calculate_all_scores(
                split_patch_scores
            )
        )

        print(
            f"DEFECT "
            f"{index + 1:02d}/"
            f"{len(defect_samples)}"
        )


    # --------------------------------------------------------
    # AUROC for each scoring rule
    # --------------------------------------------------------

    scoring_rules = [
        "max",
        "top3_mean",
        "top5_mean",
        "top10_mean",
        "p95",
        "p99",
    ]

    labels = (
        [0] * len(good_samples)
        +
        [1] * len(defect_samples)
    )

    rows = []


    for rule in scoring_rules:

        raw_scores = (
            [
                x[rule]
                for x in good_raw_scores
            ]
            +
            [
                x[rule]
                for x in defect_raw_scores
            ]
        )

        split_scores = (
            [
                x[rule]
                for x in good_split_scores
            ]
            +
            [
                x[rule]
                for x in defect_split_scores
            ]
        )


        raw_auroc = calculate_auroc(
            labels,
            raw_scores
        )

        shiftsplit_auroc = calculate_auroc(
            labels,
            split_scores
        )

        rows.append(
            {
                "condition":
                    condition,

                "scoring_rule":
                    rule,

                "raw_auroc":
                    raw_auroc,

                "shiftsplit_auroc":
                    shiftsplit_auroc,

                "delta_auroc":
                    (
                        shiftsplit_auroc
                        -
                        raw_auroc
                    )
            }
        )


    return rows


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


    extractor = DINOFeatureExtractor()


    memory = torch.load(
        MEMORY_PATH,
        map_location="cpu"
    )


    detector = DINONearestNeighbor(
        memory
    )


    shiftsplit = ShiftSplit(
        lambda_low_rank=LAMBDA_LOW_RANK,
        lambda_sparse=LAMBDA_SPARSE,
        num_iterations=NUM_ITERATIONS
    )


    all_rows = []


    for condition in [
        "clean",
        "noise"
    ]:

        rows = evaluate_condition(
            condition,
            good_samples,
            defect_samples,
            extractor,
            detector,
            shiftsplit
        )

        all_rows.extend(
            rows
        )


    results = pd.DataFrame(
        all_rows
    )


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    results.to_csv(
        OUTPUT_PATH,
        index=False
    )


    print()
    print()
    print(
        "============================================================"
    )

    print(
        "IMAGE SCORING RULE COMPARISON"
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
        "Results saved to:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()