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
    "results/tables/ablation_results.csv"
)


# ============================================================
# Convert matrix rows into patch scores
# ============================================================

def row_norm_scores(matrix):
    """
    For a matrix with shape [256, 384],
    calculate one L2 score per patch.

    Output shape:
        [256]
    """

    return torch.linalg.vector_norm(
        matrix,
        ord=2,
        dim=1,
    )


# ============================================================
# Image score
# ============================================================

def top5_mean_score(patch_scores):
    """
    Take the 5 largest patch scores
    and calculate their average.
    """

    top_values = torch.topk(
        patch_scores,
        k=5,
    ).values

    return top_values.mean().item()


# ============================================================
# Process one image
# ============================================================

def get_component_scores(
    image,
    extractor,
    detector,
    shiftsplit,
):
    """
    Calculate image-level anomaly scores from:

        R
        L
        S
        E

    using top-5 mean aggregation.
    """

    # --------------------------------------------------------
    # 1. DINO features
    # --------------------------------------------------------

    features = (
        extractor.extract_patch_features_from_image(
            image
        )
    )


    # --------------------------------------------------------
    # 2. Raw nearest-normal residual R
    # --------------------------------------------------------

    raw_result = detector.score(
        features
    )

    R = raw_result[
        "residuals"
    ]


    # --------------------------------------------------------
    # 3. ShiftSplit decomposition
    # --------------------------------------------------------

    split_result = shiftsplit.decompose(
        R
    )

    L = split_result["L"]

    S = split_result["S"]


    # --------------------------------------------------------
    # 4. Reconstruction leftover E
    # --------------------------------------------------------

    E = R - L - S


    # --------------------------------------------------------
    # 5. Convert every component to patch scores
    # --------------------------------------------------------

    R_patch_scores = row_norm_scores(
        R
    )

    L_patch_scores = row_norm_scores(
        L
    )

    S_patch_scores = row_norm_scores(
        S
    )

    E_patch_scores = row_norm_scores(
        E
    )


    # --------------------------------------------------------
    # 6. Convert patch scores to image scores
    # --------------------------------------------------------

    scores = {
        "R":
            top5_mean_score(
                R_patch_scores
            ),

        "L":
            top5_mean_score(
                L_patch_scores
            ),

        "S":
            top5_mean_score(
                S_patch_scores
            ),

        "E":
            top5_mean_score(
                E_patch_scores
            ),
    }

    return scores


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

    np.random.seed(SEED)

    good_scores = []
    defect_scores = []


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


    # --------------------------------------------------------
    # GOOD images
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


        scores = get_component_scores(
            image,
            extractor,
            detector,
            shiftsplit
        )


        good_scores.append(
            scores
        )


        print(
            f"GOOD "
            f"{index + 1:02d}/"
            f"{len(good_samples)}"
        )


    # --------------------------------------------------------
    # DEFECT images
    # --------------------------------------------------------

    for index, sample in enumerate(
        defect_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")


        scores = get_component_scores(
            image,
            extractor,
            detector,
            shiftsplit
        )


        defect_scores.append(
            scores
        )


        print(
            f"DEFECT "
            f"{index + 1:02d}/"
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


    components = [
        "R",
        "L",
        "S",
        "E",
    ]

    rows = []


    # --------------------------------------------------------
    # AUROC for every component
    # --------------------------------------------------------

    for component in components:

        scores = (
            [
                item[component]
                for item in good_scores
            ]
            +
            [
                item[component]
                for item in defect_scores
            ]
        )


        auroc = calculate_auroc(
            labels,
            scores
        )


        rows.append(
            {
                "condition":
                    condition,

                "component":
                    component,

                "auroc":
                    auroc,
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

    extractor = DINOFeatureExtractor()


    # --------------------------------------------------------
    # Normal memory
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
    # Conditions
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Print final table
    # --------------------------------------------------------

    print()
    print()
    print(
        "============================================================"
    )

    print(
        "COMPONENT ABLATION RESULTS"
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