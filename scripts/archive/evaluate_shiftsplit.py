import torch
import numpy as np

from PIL import Image

from data.datasets import MVTecBottleDataset
from data.shifts import apply_noise

from models.dino_features import DINOFeatureExtractor
from baselines.dino_knn import DINONearestNeighbor
from models.shiftsplit import ShiftSplit

from evaluation.metrics import calculate_auroc


# ---------------------------------------------------------
# 1. Reproducibility
# ---------------------------------------------------------

np.random.seed(42)


# ---------------------------------------------------------
# 2. Load dataset
# ---------------------------------------------------------

dataset = MVTecBottleDataset()

test_samples = dataset.get_test_samples()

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

print("Good images:", len(good_samples))
print("Defective images:", len(defect_samples))


# ---------------------------------------------------------
# 3. Load DINO and normal memory
# ---------------------------------------------------------

extractor = DINOFeatureExtractor()

memory = torch.load(
    "results/normal_memory.pt",
    map_location="cpu"
)

detector = DINONearestNeighbor(
    memory
)


# ---------------------------------------------------------
# 4. Create ShiftSplit model
# ---------------------------------------------------------

shiftsplit = ShiftSplit(
    lambda_low_rank=10.0,
    lambda_sparse=8.0,
    num_iterations=20,
)


# ---------------------------------------------------------
# 5. Get raw residuals and raw baseline score
# ---------------------------------------------------------

def get_raw_result(image):

    features = (
        extractor
        .extract_patch_features_from_image(
            image
        )
    )

    result = detector.score(
        features
    )

    patch_scores = (
        result["patch_scores"]
        .detach()
        .cpu()
    )

    residuals = (
        result["residuals"]
        .detach()
    )

    raw_image_score = (
        patch_scores
        .max()
        .item()
    )

    return (
        residuals,
        raw_image_score
    )


# ---------------------------------------------------------
# 6. ShiftSplit sparse image score
# ---------------------------------------------------------

def get_shiftsplit_score(
    residual_matrix
):

    result = shiftsplit.decompose(
        residual_matrix
    )

    S = result["S"]

    # One sparse strength per patch
    sparse_patch_scores = (
        torch.linalg.vector_norm(
            S,
            ord=2,
            dim=1
        )
    )

    # Most suspicious sparse patch
    shiftsplit_image_score = (
        sparse_patch_scores
        .max()
        .item()
    )

    return shiftsplit_image_score


# ---------------------------------------------------------
# 7. Evaluate defective images once
# ---------------------------------------------------------

print("\n================================")
print("EVALUATING CLEAN DEFECTS")
print("================================")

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
            image
        )
    )

    shiftsplit_score = (
        get_shiftsplit_score(
            residuals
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


# ---------------------------------------------------------
# 8. Evaluate GOOD images:
#
# clean
# noisy
# ---------------------------------------------------------

conditions = [
    "clean",
    "noise",
]

results = {}


for condition in conditions:

    print("\n================================")
    print(
        f"EVALUATING GOOD: "
        f"{condition.upper()}"
    )
    print("================================")

    good_raw_scores = []
    good_shiftsplit_scores = []


    for index, sample in enumerate(
        good_samples
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")


        if condition == "noise":

            image = apply_noise(
                image,
                std=20
            )


        residuals, raw_score = (
            get_raw_result(
                image
            )
        )


        shiftsplit_score = (
            get_shiftsplit_score(
                residuals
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


    # -----------------------------------------------------
    # 9. AUROC for RAW baseline
    # -----------------------------------------------------

    labels = (
        [0] * len(good_samples)
        +
        [1] * len(defect_samples)
    )


    raw_scores = (
        good_raw_scores
        +
        defect_raw_scores
    )


    raw_auroc = calculate_auroc(
        labels,
        raw_scores
    )


    # -----------------------------------------------------
    # 10. AUROC for ShiftSplit
    # -----------------------------------------------------

    shiftsplit_scores = (
        good_shiftsplit_scores
        +
        defect_shiftsplit_scores
    )


    shiftsplit_auroc = (
        calculate_auroc(
            labels,
            shiftsplit_scores
        )
    )


    # -----------------------------------------------------
    # 11. Store results
    # -----------------------------------------------------

    results[condition] = {
        "raw_auroc": raw_auroc,
        "shiftsplit_auroc":
            shiftsplit_auroc,

        "raw_good_mean":
            np.mean(
                good_raw_scores
            ),

        "shift_good_mean":
            np.mean(
                good_shiftsplit_scores
            ),

        "raw_defect_mean":
            np.mean(
                defect_raw_scores
            ),

        "shift_defect_mean":
            np.mean(
                defect_shiftsplit_scores
            ),
    }


# ---------------------------------------------------------
# 12. Final comparison
# ---------------------------------------------------------

print("\n")
print("============================================================")
print("RAW BASELINE VS SHIFTSPLIT")
print("============================================================")

print(
    f"{'Condition':12s}"
    f"{'Raw AUROC':>12s}"
    f"{'Shift AUROC':>14s}"
    f"{'Improvement':>14s}"
)

print("-" * 52)


for condition, result in (
    results.items()
):

    improvement = (
        result[
            "shiftsplit_auroc"
        ]
        -
        result[
            "raw_auroc"
        ]
    )

    print(
        f"{condition:12s}"
        f"{result['raw_auroc']:12.4f}"
        f"{result['shiftsplit_auroc']:14.4f}"
        f"{improvement:14.4f}"
    )


print("\n")
print("============================================================")
print("MEAN IMAGE SCORES")
print("============================================================")


for condition, result in (
    results.items()
):

    print(
        f"\n{condition.upper()}"
    )

    print(
        f"Raw good mean: "
        f"{result['raw_good_mean']:.4f}"
    )

    print(
        f"Raw defect mean: "
        f"{result['raw_defect_mean']:.4f}"
    )

    print(
        f"ShiftSplit good mean: "
        f"{result['shift_good_mean']:.4f}"
    )

    print(
        f"ShiftSplit defect mean: "
        f"{result['shift_defect_mean']:.4f}"
    )