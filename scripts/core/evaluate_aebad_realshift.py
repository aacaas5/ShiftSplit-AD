from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from baselines.dino_knn import (
    DINONearestNeighbor
)

from data.aebad_dataset import (
    AeBADSDataset
)

from models.dino_features import (
    DINOFeatureExtractor
)

from models.shiftsplit import (
    ShiftSplit
)


# ============================================================
# SETTINGS
# ============================================================

SEED = 42

LAMBDA_LOW_RANK = 10.0
LAMBDA_SPARSE = 8.0
NUM_ITERATIONS = 20

# Locked earlier using Bottle development.
FUSION_ALPHA = 0.75

MEMORY_PATH = Path(
    "results/memory_banks/aebad_s.pt"
)

OUTPUT_PATH = Path(
    "results/tables/aebad_realshift_results.csv"
)

PREDICTION_PATH = Path(
    "results/tables/aebad_realshift_predictions.csv"
)


# ============================================================
# Top-5 mean
# ============================================================

def top5_mean(
    patch_scores,
):

    values = torch.topk(
        patch_scores,
        k=5
    ).values

    return values.mean().item()


# ============================================================
# Row score
# ============================================================

def row_norms(
    matrix,
):

    return torch.linalg.vector_norm(
        matrix,
        ord=2,
        dim=1
    )


# ============================================================
# Score one image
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
    # Nearest-normal residual R
    # --------------------------------------------------------

    result = detector.score(
        features
    )


    R = result[
        "residuals"
    ]


    # --------------------------------------------------------
    # ShiftSplit
    # --------------------------------------------------------

    split = shiftsplit.decompose(
        R
    )


    L = split[
        "L"
    ]

    S = split[
        "S"
    ]


    # --------------------------------------------------------
    # Patch scores
    # --------------------------------------------------------

    R_scores = row_norms(
        R
    )

    L_scores = row_norms(
        L
    )

    S_scores = row_norms(
        S
    )


    # --------------------------------------------------------
    # Locked fusion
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
# Main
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
    # Dataset
    # --------------------------------------------------------

    dataset = AeBADSDataset()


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
        "AeBAD-S test good:",
        len(good_samples)
    )

    print(
        "AeBAD-S test defects:",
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
        map_location="cpu"
    )


    print(
        "Memory shape:",
        tuple(
            memory.shape
        )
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


    methods = [
        "raw",
        "S_only",
        "fusion_0.75",
    ]


    scores_by_method = {
        method: []
        for method in methods
    }


    labels = []

    prediction_rows = []


    # ========================================================
    # Evaluate all test images
    # ========================================================

    for index, sample in enumerate(
        samples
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


        label = sample[
            "label"
        ]


        labels.append(
            label
        )


        for method in methods:

            score = scores[
                method
            ]


            scores_by_method[
                method
            ].append(
                score
            )


            prediction_rows.append(
                {
                    "image":
                        str(
                            sample[
                                "image_path"
                            ]
                        ),

                    "defect_type":
                        sample[
                            "defect_type"
                        ],

                    "label":
                        label,

                    "method":
                        method,

                    "score":
                        score,
                }
            )


        print(
            f"{index + 1:04d}/"
            f"{len(samples)} "
            f"{sample['defect_type']:12s} "
            f"raw={scores['raw']:.3f} "
            f"S={scores['S_only']:.3f} "
            f"fusion={scores['fusion_0.75']:.3f}"
        )


    # ========================================================
    # Metrics
    # ========================================================

    rows = []


    for method in methods:

        method_scores = (
            scores_by_method[
                method
            ]
        )


        auroc = roc_auc_score(
            labels,
            method_scores
        )


        auprc = (
            average_precision_score(
                labels,
                method_scores
            )
        )


        good_scores = [
            score
            for score, label
            in zip(
                method_scores,
                labels
            )
            if label == 0
        ]


        defect_scores = [
            score
            for score, label
            in zip(
                method_scores,
                labels
            )
            if label == 1
        ]


        rows.append(
            {
                "method":
                    method,

                "auroc":
                    auroc,

                "auprc":
                    auprc,

                "good_mean":
                    float(
                        np.mean(
                            good_scores
                        )
                    ),

                "defect_mean":
                    float(
                        np.mean(
                            defect_scores
                        )
                    ),
            }
        )


    results = pd.DataFrame(
        rows
    )


    predictions = pd.DataFrame(
        prediction_rows
    )


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    results.to_csv(
        OUTPUT_PATH,
        index=False
    )


    predictions.to_csv(
        PREDICTION_PATH,
        index=False
    )


    # ========================================================
    # Final output
    # ========================================================

    print()
    print()
    print(
        "============================================================"
    )

    print(
        "AEBAD-S REAL DOMAIN SHIFT RESULTS"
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


    print(
        "Predictions saved to:"
    )

    print(
        PREDICTION_PATH
    )


if __name__ == "__main__":
    main()