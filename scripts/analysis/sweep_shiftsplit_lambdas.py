import torch
import numpy as np
import pandas as pd

from PIL import Image

from data.datasets import MVTecBottleDataset
from data.shifts import apply_noise

from models.dino_features import DINOFeatureExtractor
from baselines.dino_knn import DINONearestNeighbor
from models.shiftsplit import ShiftSplit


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


# ---------------------------------------------------------
# 3. Select one good and one defect example
# ---------------------------------------------------------

good_sample = good_samples[0]
defect_sample = defect_samples[0]


good_image = Image.open(
    good_sample["image_path"]
).convert("RGB")


noisy_good_image = apply_noise(
    good_image,
    std=20
)


defect_image = Image.open(
    defect_sample["image_path"]
).convert("RGB")


# ---------------------------------------------------------
# 4. Load DINO and memory bank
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
# 5. Get residual matrix
# ---------------------------------------------------------

def get_residual_matrix(image):

    features = (
        extractor
        .extract_patch_features_from_image(
            image
        )
    )

    result = detector.score(
        features
    )

    return result["residuals"]


noise_R = get_residual_matrix(
    noisy_good_image
)

defect_R = get_residual_matrix(
    defect_image
)


print(
    "Noise residual shape:",
    noise_R.shape
)

print(
    "Defect residual shape:",
    defect_R.shape
)


# ---------------------------------------------------------
# 6. Sparse-component statistics
# ---------------------------------------------------------

def sparse_statistics(S):

    # One strength value for each patch row
    row_strengths = torch.linalg.vector_norm(
        S,
        ord=2,
        dim=1
    )

    # Overall sparse energy
    sparse_energy = torch.linalg.norm(
        S
    ).item()

    # Strongest sparse patch
    max_sparse_patch = row_strengths.max().item()

    # Mean sparse strength
    mean_sparse_patch = row_strengths.mean().item()

    # Number of effectively active rows
    #
    # We consider a patch active when its sparse
    # strength is larger than a very small value.
    active_rows = (
        row_strengths > 1e-6
    ).sum().item()

    return {
        "sparse_energy": sparse_energy,
        "max_sparse_patch": max_sparse_patch,
        "mean_sparse_patch": mean_sparse_patch,
        "active_rows": active_rows,
    }


# ---------------------------------------------------------
# 7. Lambda values to test
# ---------------------------------------------------------

lambda_low_rank_values = [
    2.0,
    5.0,
    10.0,
    15.0,
]


lambda_sparse_values = [
    2.0,
    5.0,
    8.0,
    12.0,
]


# ---------------------------------------------------------
# 8. Run sweep
# ---------------------------------------------------------

rows = []


for lambda_low_rank in lambda_low_rank_values:

    for lambda_sparse in lambda_sparse_values:

        print("\n====================================")
        print(
            f"lambda_L={lambda_low_rank}, "
            f"lambda_S={lambda_sparse}"
        )
        print("====================================")


        model = ShiftSplit(
            lambda_low_rank=lambda_low_rank,
            lambda_sparse=lambda_sparse,
            num_iterations=20,
        )


        # -------------------------------------------------
        # Noisy good decomposition
        # -------------------------------------------------

        noise_result = model.decompose(
            noise_R
        )

        noise_stats = sparse_statistics(
            noise_result["S"]
        )


        # -------------------------------------------------
        # Real defect decomposition
        # -------------------------------------------------

        defect_result = model.decompose(
            defect_R
        )

        defect_stats = sparse_statistics(
            defect_result["S"]
        )


        # -------------------------------------------------
        # Defect-to-noise sparse energy ratio
        # -------------------------------------------------

        ratio = (
            defect_stats["sparse_energy"]
            /
            (
                noise_stats["sparse_energy"]
                + 1e-8
            )
        )


        row = {
            "lambda_L": lambda_low_rank,
            "lambda_S": lambda_sparse,

            "noise_error":
                noise_result[
                    "relative_error"
                ],

            "defect_error":
                defect_result[
                    "relative_error"
                ],

            "noise_sparse_energy":
                noise_stats[
                    "sparse_energy"
                ],

            "defect_sparse_energy":
                defect_stats[
                    "sparse_energy"
                ],

            "sparse_energy_ratio":
                ratio,

            "noise_active_rows":
                noise_stats[
                    "active_rows"
                ],

            "defect_active_rows":
                defect_stats[
                    "active_rows"
                ],

            "noise_max_sparse_patch":
                noise_stats[
                    "max_sparse_patch"
                ],

            "defect_max_sparse_patch":
                defect_stats[
                    "max_sparse_patch"
                ],
        }


        rows.append(
            row
        )


        print(
            f"Noise error: "
            f"{row['noise_error']:.4f}"
        )

        print(
            f"Defect error: "
            f"{row['defect_error']:.4f}"
        )

        print(
            f"Noise sparse energy: "
            f"{row['noise_sparse_energy']:.4f}"
        )

        print(
            f"Defect sparse energy: "
            f"{row['defect_sparse_energy']:.4f}"
        )

        print(
            f"Defect / Noise sparse ratio: "
            f"{row['sparse_energy_ratio']:.4f}"
        )

        print(
            f"Noise active rows: "
            f"{row['noise_active_rows']}"
        )

        print(
            f"Defect active rows: "
            f"{row['defect_active_rows']}"
        )


# ---------------------------------------------------------
# 9. Convert to DataFrame
# ---------------------------------------------------------

df = pd.DataFrame(
    rows
)


# ---------------------------------------------------------
# 10. Save all results
# ---------------------------------------------------------

output_path = (
    "results/tables/"
    "shiftsplit_lambda_sweep.csv"
)

df.to_csv(
    output_path,
    index=False
)


print(
    "\nFull sweep saved to:",
    output_path
)


# ---------------------------------------------------------
# 11. Sort by sparse-energy ratio
# ---------------------------------------------------------

ranked = df.sort_values(
    by="sparse_energy_ratio",
    ascending=False
)


print("\n")
print("======================================================")
print("TOP SETTINGS BY DEFECT / NOISE SPARSE ENERGY RATIO")
print("======================================================")

print(
    ranked[
        [
            "lambda_L",
            "lambda_S",
            "noise_error",
            "defect_error",
            "noise_sparse_energy",
            "defect_sparse_energy",
            "sparse_energy_ratio",
            "noise_active_rows",
            "defect_active_rows",
        ]
    ].head(10)
)