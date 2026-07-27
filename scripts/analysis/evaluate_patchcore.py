from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from baselines.patchcore import DINOPatchCore
from data.datasets import MVTecBottleDataset
from data.shifts import (
    apply_brightness,
    apply_contrast,
    apply_blur,
    apply_noise,
)
from evaluation.metrics import calculate_auroc
from models.dino_features import DINOFeatureExtractor


SEED = 42

PATCHCORE_MEMORY_PATH = Path(
    "results/patchcore_memory.pt"
)

OUTPUT_PATH = Path(
    "results/tables/patchcore_results.csv"
)


CONDITIONS = {
    "clean": None,
    "brightness": 1.5,
    "contrast": 1.5,
    "blur": 2.0,
    "noise": 20.0,
}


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


def top5_mean(
    patch_scores,
):

    values = patch_scores.topk(
        k=5
    ).values

    return values.mean().item()


def get_image_score(
    image,
    extractor,
    patchcore,
):

    features = (
        extractor.extract_patch_features_from_image(
            image
        )
    )

    patch_scores = patchcore.score(
        features
    )

    return top5_mean(
        patch_scores
    )


def main():

    np.random.seed(SEED)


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


    patchcore = DINOPatchCore()

    patchcore.load_memory(
        PATCHCORE_MEMORY_PATH
    )


    print(
        "PatchCore memory shape:",
        patchcore.memory_bank.shape
    )


    # ========================================================
    # Evaluate clean defects once
    # ========================================================

    defect_scores = []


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


        score = get_image_score(
            image,
            extractor,
            patchcore
        )


        defect_scores.append(
            score
        )


        print(
            f"{index + 1:02d}/"
            f"{len(defect_samples)} "
            f"score={score:.2f}"
        )


    labels = (
        [0] * len(good_samples)
        +
        [1] * len(defect_samples)
    )


    rows = []


    # ========================================================
    # Controlled shift protocol
    # ========================================================

    for condition, severity in (
        CONDITIONS.items()
    ):

        np.random.seed(SEED)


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


        good_scores = []


        for index, sample in enumerate(
            good_samples
        ):

            image = Image.open(
                sample["image_path"]
            ).convert("RGB")


            image = apply_shift(
                image,
                condition,
                severity
            )


            score = get_image_score(
                image,
                extractor,
                patchcore
            )


            good_scores.append(
                score
            )


            print(
                f"{index + 1:02d}/"
                f"{len(good_samples)} "
                f"score={score:.2f}"
            )


        scores = (
            good_scores
            +
            defect_scores
        )


        auroc = calculate_auroc(
            labels,
            scores
        )


        rows.append(
            {
                "condition":
                    condition,

                "severity":
                    severity,

                "patchcore_auroc":
                    auroc,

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


        print()
        print(
            f"PatchCore-style AUROC = "
            f"{auroc:.4f}"
        )


    results = pd.DataFrame(
        rows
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
        "PATCHCORE-STYLE RESULTS"
    )

    print(
        "============================================================"
    )


    print(
        results[
            [
                "condition",
                "patchcore_auroc",
                "good_mean",
                "defect_mean",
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