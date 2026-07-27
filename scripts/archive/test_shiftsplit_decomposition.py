import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

from data.datasets import MVTecBottleDataset
from data.shifts import apply_noise

from models.dino_features import (
    DINOFeatureExtractor
)

from baselines.dino_knn import (
    DINONearestNeighbor
)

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
# 3. Select samples
# ---------------------------------------------------------

good_sample = good_samples[0]

defect_sample = defect_samples[0]


clean_image = Image.open(
    good_sample["image_path"]
).convert("RGB")


noise_image = apply_noise(
    clean_image,
    std=20
)


defect_image = Image.open(
    defect_sample["image_path"]
).convert("RGB")


# ---------------------------------------------------------
# 4. Load DINO
# ---------------------------------------------------------

extractor = DINOFeatureExtractor()


# ---------------------------------------------------------
# 5. Load normal memory bank
# ---------------------------------------------------------

memory = torch.load(
    "results/normal_memory.pt",
    map_location="cpu"
)


detector = DINONearestNeighbor(
    memory
)


# ---------------------------------------------------------
# 6. Create ShiftSplit
# ---------------------------------------------------------

shiftsplit = ShiftSplit(
    lambda_low_rank=15.0,
    lambda_sparse=12.0,
    num_iterations=20,
)


# ---------------------------------------------------------
# 7. Get residual matrix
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


# ---------------------------------------------------------
# 8. Turn matrix rows into spatial maps
# ---------------------------------------------------------

def matrix_to_map(matrix):

    row_strength = torch.linalg.vector_norm(
        matrix,
        ord=2,
        dim=1
    )

    return row_strength.reshape(
        16,
        16
    ).numpy()


# ---------------------------------------------------------
# 9. Run decomposition
# ---------------------------------------------------------

images = {
    "Clean Good": clean_image,
    "Noisy Good": noise_image,
    "Real Defect": defect_image,
}


decompositions = {}


for name, image in images.items():

    print(
        f"\nProcessing: {name}"
    )

    R = get_residual_matrix(
        image
    )

    result = shiftsplit.decompose(
        R
    )

    decompositions[name] = result

    print(
        "Relative reconstruction error:",
        f"{result['relative_error']:.4f}"
    )


# ---------------------------------------------------------
# 10. Build maps
# ---------------------------------------------------------

maps = {}


for name, result in decompositions.items():

    maps[name] = {
        "R": matrix_to_map(
            result["R"]
        ),

        "L": matrix_to_map(
            result["L"]
        ),

        "S": matrix_to_map(
            result["S"]
        ),
    }


# ---------------------------------------------------------
# 11. Use common scale for comparison
# ---------------------------------------------------------

maximum_value = max(
    maps[name][component].max()

    for name in maps

    for component in ["R", "L", "S"]
)


# ---------------------------------------------------------
# 12. Plot
# ---------------------------------------------------------

fig, axes = plt.subplots(
    3,
    4,
    figsize=(14, 10)
)


for row, (
    name,
    image
) in enumerate(images.items()):

    axes[row, 0].imshow(
        image
    )

    axes[row, 0].set_title(
        name
    )


    raw_plot = axes[row, 1].imshow(
        maps[name]["R"],
        vmin=0,
        vmax=maximum_value
    )

    axes[row, 1].set_title(
        "Raw R"
    )


    axes[row, 2].imshow(
        maps[name]["L"],
        vmin=0,
        vmax=maximum_value
    )

    axes[row, 2].set_title(
        "Low-Rank L"
    )


    axes[row, 3].imshow(
        maps[name]["S"],
        vmin=0,
        vmax=maximum_value
    )

    axes[row, 3].set_title(
        "Sparse S"
    )


for axis in axes.flat:
    axis.axis("off")


fig.colorbar(
    raw_plot,
    ax=axes,
    fraction=0.02,
    pad=0.02,
    label="Residual strength"
)


plt.suptitle(
    "ShiftSplit Prototype: R = L + S"
)


plt.savefig(
    "results/figures/"
    "shiftsplit_decomposition.png",
    dpi=300,
    bbox_inches="tight"
)


print(
    "\nSaved figure to:"
)

print(
    "results/figures/"
    "shiftsplit_decomposition.png"
)


plt.show()