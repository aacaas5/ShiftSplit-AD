import torch
import numpy as np
import pandas as pd

from PIL import Image

from data.datasets import MVTecBottleDataset
from data.shifts import apply_noise

from models.dino_features import DINOFeatureExtractor
from baselines.dino_knn import DINONearestNeighbor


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


print("Clean good images:", len(good_samples))
print("Noisy good images:", len(good_samples))
print("Defective images:", len(defect_samples))


# ---------------------------------------------------------
# 3. Load DINO and memory bank
# ---------------------------------------------------------

extractor = DINOFeatureExtractor()

memory = torch.load(
    "results/normal_memory.pt",
    map_location="cpu"
)

detector = DINONearestNeighbor(memory)


# ---------------------------------------------------------
# 4. Helper: get residual matrix and patch scores
# ---------------------------------------------------------

def get_residual_and_scores(image):

    features = extractor.extract_patch_features_from_image(
        image
    )

    result = detector.score(features)

    residuals = result["residuals"].detach().cpu().float()

    patch_scores = result["patch_scores"].detach().cpu().float()

    return residuals, patch_scores


# ---------------------------------------------------------
# 5. Helper: SVD concentration
# ---------------------------------------------------------

def svd_component_count(R, target=0.90):

    singular_values = torch.linalg.svdvals(R)

    energy = singular_values ** 2

    cumulative_energy = torch.cumsum(
        energy,
        dim=0
    ) / energy.sum()

    index = torch.where(
        cumulative_energy >= target
    )[0][0]

    return int(index.item()) + 1


# ---------------------------------------------------------
# 6. Helper: spatial anomaly concentration
# ---------------------------------------------------------

def spatial_patch_count(
    patch_scores,
    target=0.80
):

    energy = patch_scores ** 2

    sorted_energy, _ = torch.sort(
        energy,
        descending=True
    )

    cumulative_energy = torch.cumsum(
        sorted_energy,
        dim=0
    ) / sorted_energy.sum()

    index = torch.where(
        cumulative_energy >= target
    )[0][0]

    return int(index.item()) + 1


# ---------------------------------------------------------
# 7. Helper: analyze one image
# ---------------------------------------------------------

def analyze_image(
    image,
    condition,
    label,
    defect_type,
    image_name
):

    R, patch_scores = get_residual_and_scores(
        image
    )

    # Most suspicious patch
    image_score = patch_scores.max().item()

    # Spectral / low-rank statistics
    svd_k90 = svd_component_count(
        R,
        target=0.90
    )

    svd_k95 = svd_component_count(
        R,
        target=0.95
    )

    # Spatial concentration statistics
    spatial_k50 = spatial_patch_count(
        patch_scores,
        target=0.50
    )

    spatial_k80 = spatial_patch_count(
        patch_scores,
        target=0.80
    )

    spatial_k90 = spatial_patch_count(
        patch_scores,
        target=0.90
    )

    return {
        "image_name": image_name,
        "condition": condition,
        "label": label,
        "defect_type": defect_type,

        "image_score": image_score,

        "svd_k90": svd_k90,
        "svd_k95": svd_k95,

        "spatial_k50": spatial_k50,
        "spatial_k80": spatial_k80,
        "spatial_k90": spatial_k90,
    }


# ---------------------------------------------------------
# 8. Store all results here
# ---------------------------------------------------------

rows = []


# ---------------------------------------------------------
# 9. Analyze clean good images
# ---------------------------------------------------------

print("\n================================")
print("ANALYZING CLEAN GOOD")
print("================================")

for index, sample in enumerate(good_samples):

    image = Image.open(
        sample["image_path"]
    ).convert("RGB")

    row = analyze_image(
        image=image,
        condition="clean_good",
        label=0,
        defect_type="good",
        image_name=sample["image_path"].name,
    )

    rows.append(row)

    print(
        f"{index + 1:02d}/{len(good_samples)} "
        f"score={row['image_score']:.2f} "
        f"SVD90={row['svd_k90']:3d} "
        f"Spatial80={row['spatial_k80']:3d}"
    )


# ---------------------------------------------------------
# 10. Analyze noisy good images
# ---------------------------------------------------------

print("\n================================")
print("ANALYZING NOISY GOOD")
print("================================")

for index, sample in enumerate(good_samples):

    image = Image.open(
        sample["image_path"]
    ).convert("RGB")

    noisy_image = apply_noise(
        image,
        std=20
    )

    row = analyze_image(
        image=noisy_image,
        condition="noisy_good",
        label=0,
        defect_type="good",
        image_name=sample["image_path"].name,
    )

    rows.append(row)

    print(
        f"{index + 1:02d}/{len(good_samples)} "
        f"score={row['image_score']:.2f} "
        f"SVD90={row['svd_k90']:3d} "
        f"Spatial80={row['spatial_k80']:3d}"
    )


# ---------------------------------------------------------
# 11. Analyze real defects
# ---------------------------------------------------------

print("\n================================")
print("ANALYZING REAL DEFECTS")
print("================================")

for index, sample in enumerate(defect_samples):

    image = Image.open(
        sample["image_path"]
    ).convert("RGB")

    row = analyze_image(
        image=image,
        condition="real_defect",
        label=1,
        defect_type=sample["defect_type"],
        image_name=sample["image_path"].name,
    )

    rows.append(row)

    print(
        f"{index + 1:02d}/{len(defect_samples)} "
        f"{sample['defect_type']:15s} "
        f"score={row['image_score']:.2f} "
        f"SVD90={row['svd_k90']:3d} "
        f"Spatial80={row['spatial_k80']:3d}"
    )


# ---------------------------------------------------------
# 12. Convert everything into a table
# ---------------------------------------------------------

df = pd.DataFrame(rows)


# ---------------------------------------------------------
# 13. Save detailed CSV
# ---------------------------------------------------------

output_path = (
    "results/tables/"
    "dataset_structure_diagnostics.csv"
)

df.to_csv(
    output_path,
    index=False
)

print(
    "\nDetailed results saved to:",
    output_path
)


# ---------------------------------------------------------
# 14. Print group averages
# ---------------------------------------------------------

summary = (
    df
    .groupby("condition")
    [
        [
            "image_score",
            "svd_k90",
            "svd_k95",
            "spatial_k50",
            "spatial_k80",
            "spatial_k90",
        ]
    ]
    .mean()
)


print("\n")
print("======================================================")
print("DATASET-LEVEL STRUCTURE SUMMARY")
print("======================================================")

print(summary)


# ---------------------------------------------------------
# 15. Save summary CSV
# ---------------------------------------------------------

summary_path = (
    "results/tables/"
    "dataset_structure_summary.csv"
)

summary.to_csv(
    summary_path
)

print(
    "\nSummary saved to:",
    summary_path
)