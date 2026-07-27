from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from baselines.dino_knn import DINONearestNeighbor
from data.datasets import MVTecBottleDataset
from models.dino_features import DINOFeatureExtractor
from models.shiftsplit import ShiftSplit


# ============================================================
# Settings
# ============================================================

LAMBDA_LOW_RANK = 10.0
LAMBDA_SPARSE = 8.0
NUM_ITERATIONS = 20

MEMORY_PATH = Path(
    "results/normal_memory.pt"
)

OUTPUT_PATH = Path(
    "results/tables/localization_results.csv"
)


# ============================================================
# Convert 256 patch scores into 16 x 16 map
# ============================================================

def patch_scores_to_map(
    patch_scores,
    image_height,
    image_width,
):
    """
    DINO gives 256 patch scores.

    256 = 16 x 16.

    We reshape them into a spatial map and enlarge
    that map to the original image size.
    """

    patch_map = patch_scores.reshape(
        1,
        1,
        16,
        16,
    )


    resized_map = torch.nn.functional.interpolate(
        patch_map,
        size=(
            image_height,
            image_width,
        ),
        mode="bilinear",
        align_corners=False,
    )


    return (
        resized_map
        .squeeze()
        .detach()
        .cpu()
        .numpy()
    )


# ============================================================
# Load ground-truth defect mask
# ============================================================

def load_mask(
    mask_path,
    image_height,
    image_width,
):
    """
    Ground-truth mask:

        0 = normal pixel
        1 = defect pixel
    """

    mask = Image.open(
        mask_path
    ).convert("L")


    mask = mask.resize(
        (
            image_width,
            image_height,
        ),
        Image.Resampling.NEAREST,
    )


    mask = np.array(mask)


    mask = (
        mask > 0
    ).astype(
        np.uint8
    )


    return mask


# ============================================================
# Calculate pixel metrics
# ============================================================

def pixel_metrics(
    ground_truth,
    anomaly_map,
):

    y_true = (
        ground_truth
        .reshape(-1)
    )

    y_score = (
        anomaly_map
        .reshape(-1)
    )


    auroc = roc_auc_score(
        y_true,
        y_score,
    )


    auprc = average_precision_score(
        y_true,
        y_score,
    )


    return auroc, auprc


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = MVTecBottleDataset()

    samples = dataset.get_test_samples()


    defect_samples = [
        sample
        for sample in samples
        if sample["label"] == 1
    ]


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
        map_location="cpu",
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
        num_iterations=NUM_ITERATIONS,
    )


    rows = []


    pooled_ground_truth = []

    pooled_raw_scores = []

    pooled_shift_scores = []


    # ========================================================
    # Evaluate every real defect
    # ========================================================

    for index, sample in enumerate(
        defect_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")


        image_width, image_height = (
            image.size
        )


        # ----------------------------------------------------
        # DINO features
        # ----------------------------------------------------

        features = (
            extractor.extract_patch_features_from_image(
                image
            )
        )


        # ----------------------------------------------------
        # Raw residual R
        # ----------------------------------------------------

        raw_result = detector.score(
            features
        )


        R = raw_result[
            "residuals"
        ]


        raw_patch_scores = (
            torch.linalg.vector_norm(
                R,
                ord=2,
                dim=1,
            )
        )


        # ----------------------------------------------------
        # ShiftSplit
        # ----------------------------------------------------

        split_result = shiftsplit.decompose(
            R
        )


        S = split_result[
            "S"
        ]


        split_patch_scores = (
            torch.linalg.vector_norm(
                S,
                ord=2,
                dim=1,
            )
        )


        # ----------------------------------------------------
        # 16 x 16 -> original image size
        # ----------------------------------------------------

        raw_map = patch_scores_to_map(
            raw_patch_scores,
            image_height,
            image_width,
        )


        shift_map = patch_scores_to_map(
            split_patch_scores,
            image_height,
            image_width,
        )


        # ----------------------------------------------------
        # Ground truth
        # ----------------------------------------------------

        mask_path = sample[
            "mask_path"
        ]


        if mask_path is None:
            continue


        ground_truth = load_mask(
            mask_path,
            image_height,
            image_width,
        )


        # ----------------------------------------------------
        # Per-image metrics
        # ----------------------------------------------------

        raw_auroc, raw_auprc = (
            pixel_metrics(
                ground_truth,
                raw_map,
            )
        )


        shift_auroc, shift_auprc = (
            pixel_metrics(
                ground_truth,
                shift_map,
            )
        )


        rows.append(
            {
                "image":
                    sample[
                        "image_path"
                    ].name,

                "defect_type":
                    sample[
                        "defect_type"
                    ],

                "raw_pixel_auroc":
                    raw_auroc,

                "raw_pixel_auprc":
                    raw_auprc,

                "shiftsplit_pixel_auroc":
                    shift_auroc,

                "shiftsplit_pixel_auprc":
                    shift_auprc,
            }
        )


        # ----------------------------------------------------
        # Save pixels for pooled metric
        # ----------------------------------------------------

        pooled_ground_truth.append(
            ground_truth.reshape(-1)
        )


        pooled_raw_scores.append(
            raw_map.reshape(-1)
        )


        pooled_shift_scores.append(
            shift_map.reshape(-1)
        )


        print(
            f"{index + 1:02d}/"
            f"{len(defect_samples)} "
            f"{sample['defect_type']:15s} "
            f"Raw={raw_auroc:.3f} "
            f"ShiftSplit={shift_auroc:.3f}"
        )


    # ========================================================
    # Pooled pixel evaluation
    # ========================================================

    pooled_ground_truth = np.concatenate(
        pooled_ground_truth
    )


    pooled_raw_scores = np.concatenate(
        pooled_raw_scores
    )


    pooled_shift_scores = np.concatenate(
        pooled_shift_scores
    )


    pooled_raw_auroc = roc_auc_score(
        pooled_ground_truth,
        pooled_raw_scores,
    )


    pooled_raw_auprc = (
        average_precision_score(
            pooled_ground_truth,
            pooled_raw_scores,
        )
    )


    pooled_shift_auroc = roc_auc_score(
        pooled_ground_truth,
        pooled_shift_scores,
    )


    pooled_shift_auprc = (
        average_precision_score(
            pooled_ground_truth,
            pooled_shift_scores,
        )
    )


    # ========================================================
    # Save detailed results
    # ========================================================

    results = pd.DataFrame(
        rows
    )


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )


    # ========================================================
    # Final summary
    # ========================================================

    print()
    print()
    print(
        "============================================================"
    )

    print(
        "PIXEL LOCALIZATION RESULTS"
    )

    print(
        "============================================================"
    )


    print(
        f"Raw pixel AUROC:        "
        f"{pooled_raw_auroc:.4f}"
    )

    print(
        f"ShiftSplit pixel AUROC: "
        f"{pooled_shift_auroc:.4f}"
    )


    print()

    print(
        f"Raw pixel AUPRC:        "
        f"{pooled_raw_auprc:.4f}"
    )

    print(
        f"ShiftSplit pixel AUPRC: "
        f"{pooled_shift_auprc:.4f}"
    )


    print()
    print(
        "Mean per-image pixel AUROC"
    )


    print(
        f"Raw:        "
        f"{results['raw_pixel_auroc'].mean():.4f}"
    )


    print(
        f"ShiftSplit: "
        f"{results['shiftsplit_pixel_auroc'].mean():.4f}"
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