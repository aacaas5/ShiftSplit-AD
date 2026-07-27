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

CATEGORY = "bottle"

SEED = 42
NOISE_STD = 20

LAMBDA_LOW_RANK = 10.0
LAMBDA_SPARSE = 8.0
NUM_ITERATIONS = 20

ALPHAS = [
    0.00,
    0.25,
    0.50,
    0.75,
    1.00,
]

MEMORY_PATH = Path(
    "results/memory_banks/bottle.pt"
)

OUTPUT_PATH = Path(
    "results/tables/fusion_ablation_bottle.csv"
)


# ============================================================
# TOP-5 IMAGE SCORE
# ============================================================

def top5_mean(
    patch_scores,
):
    """
    Average the five largest patch anomaly scores.
    """

    top_values = torch.topk(
        patch_scores,
        k=5,
    ).values

    return top_values.mean().item()


# ============================================================
# COMPONENT PATCH SCORES
# ============================================================

def component_norm(
    matrix,
):
    """
    Convert a residual matrix into one score per patch.

    Example:

        matrix shape = [256, 384]

    Output:

        scores shape = [256]

    Each patch score is the L2 norm of its 384-D row.
    """

    return torch.linalg.vector_norm(
        matrix,
        ord=2,
        dim=1,
    )


# ============================================================
# GET ALL SCORES FOR ONE IMAGE
# ============================================================

def score_image(
    image,
    extractor,
    detector,
    shiftsplit,
):
    """
    Returns image-level scores for:

        Raw R
        L only
        S only
        L/S fusion for each alpha
    """

    # --------------------------------------------------------
    # 1. Extract DINO features
    # --------------------------------------------------------

    features = (
        extractor.extract_patch_features_from_image(
            image
        )
    )


    # --------------------------------------------------------
    # 2. Nearest-normal residual
    # --------------------------------------------------------

    result = detector.score(
        features
    )


    R = result[
        "residuals"
    ]


    # --------------------------------------------------------
    # 3. ShiftSplit decomposition
    # --------------------------------------------------------

    decomposition = (
        shiftsplit.decompose(
            R
        )
    )


    L = decomposition[
        "L"
    ]

    S = decomposition[
        "S"
    ]


    # --------------------------------------------------------
    # 4. Patch-level norms
    # --------------------------------------------------------

    R_scores = component_norm(
        R
    )

    L_scores = component_norm(
        L
    )

    S_scores = component_norm(
        S
    )


    # --------------------------------------------------------
    # 5. Raw image score
    # --------------------------------------------------------

    output = {
        "raw":
            top5_mean(
                R_scores
            ),

        "L_only":
            top5_mean(
                L_scores
            ),

        "S_only":
            top5_mean(
                S_scores
            ),
    }


    # --------------------------------------------------------
    # 6. Fusion scores
    # --------------------------------------------------------

    for alpha in ALPHAS:

        fused_patch_scores = (
            alpha
            *
            S_scores
            +
            (
                1.0
                -
                alpha
            )
            *
            L_scores
        )


        fused_image_score = (
            top5_mean(
                fused_patch_scores
            )
        )


        key = (
            f"fusion_alpha_{alpha:.2f}"
        )


        output[
            key
        ] = fused_image_score


    return output


# ============================================================
# EVALUATE ONE CONDITION
# ============================================================

def evaluate_condition(
    good_samples,
    defect_samples,
    extractor,
    detector,
    shiftsplit,
    condition,
):
    """
    Evaluate either:

        clean normals vs clean defects

    or:

        noisy normals vs clean defects
    """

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
    # Defects remain clean
    # --------------------------------------------------------

    defect_scores = {}


    print()
    print(
        "Scoring defects..."
    )


    for index, sample in enumerate(
        defect_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")


        scores = score_image(
            image,
            extractor,
            detector,
            shiftsplit,
        )


        for key, value in scores.items():

            defect_scores.setdefault(
                key,
                []
            )

            defect_scores[
                key
            ].append(
                value
            )


        print(
            f"{index + 1:03d}/"
            f"{len(defect_samples)}"
        )


    # --------------------------------------------------------
    # Good samples
    # --------------------------------------------------------

    good_scores = {}


    if condition == "noise":

        np.random.seed(
            SEED
        )


    print()
    print(
        "Scoring normal images..."
    )


    for index, sample in enumerate(
        good_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")


        if condition == "noise":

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


        for key, value in scores.items():

            good_scores.setdefault(
                key,
                []
            )

            good_scores[
                key
            ].append(
                value
            )


        print(
            f"{index + 1:03d}/"
            f"{len(good_samples)}"
        )


    # --------------------------------------------------------
    # AUROC
    # --------------------------------------------------------

    labels = (
        [0] * len(good_samples)
        +
        [1] * len(defect_samples)
    )


    rows = []


    for method in good_scores.keys():

        scores = (
            good_scores[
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
                    CATEGORY,

                "condition":
                    condition,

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
    # Dataset
    # --------------------------------------------------------

    dataset = MVTecDataset(
        root="datasets/mvtec",
        category=CATEGORY,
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
        "Category:",
        CATEGORY
    )

    print(
        "Good test images:",
        len(good_samples)
    )

    print(
        "Defect test images:",
        len(defect_samples)
    )


    # --------------------------------------------------------
    # Load DINO
    # --------------------------------------------------------

    extractor = (
        DINOFeatureExtractor()
    )


    # --------------------------------------------------------
    # Load memory bank
    # --------------------------------------------------------

    memory = torch.load(
        MEMORY_PATH,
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


    # --------------------------------------------------------
    # ShiftSplit model
    # --------------------------------------------------------

    shiftsplit = ShiftSplit(
        lambda_low_rank=LAMBDA_LOW_RANK,
        lambda_sparse=LAMBDA_SPARSE,
        num_iterations=NUM_ITERATIONS,
    )


    # --------------------------------------------------------
    # Run clean + noise
    # --------------------------------------------------------

    all_rows = []


    clean_rows = (
        evaluate_condition(
            good_samples,
            defect_samples,
            extractor,
            detector,
            shiftsplit,
            condition="clean",
        )
    )


    noise_rows = (
        evaluate_condition(
            good_samples,
            defect_samples,
            extractor,
            detector,
            shiftsplit,
            condition="noise",
        )
    )


    all_rows.extend(
        clean_rows
    )

    all_rows.extend(
        noise_rows
    )


    # --------------------------------------------------------
    # Save results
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
    # Print full table
    # --------------------------------------------------------

    print()
    print()
    print(
        "============================================================"
    )

    print(
        "FUSION ABLATION RESULTS"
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
    # Pivot for easier comparison
    # --------------------------------------------------------

    pivot = (
        results
        .pivot(
            index="method",
            columns="condition",
            values="auroc",
        )
        .reset_index()
    )


    if (
        "clean"
        in pivot.columns
        and
        "noise"
        in pivot.columns
    ):

        pivot[
            "mean_clean_noise"
        ] = (
            pivot[
                "clean"
            ]
            +
            pivot[
                "noise"
            ]
        ) / 2.0


    pivot = pivot.sort_values(
        by="mean_clean_noise",
        ascending=False,
    )


    print()
    print(
        "============================================================"
    )

    print(
        "CLEAN / NOISE COMPARISON"
    )

    print(
        "============================================================"
    )


    print(
        pivot.to_string(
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