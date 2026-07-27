import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

from data.datasets import MVTecBottleDataset
from data.shifts import apply_noise

from models.dino_features import DINOFeatureExtractor
from baselines.dino_knn import DINONearestNeighbor


# ---------------------------------------------------------
# 1. Load dataset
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
# 2. Select examples
# ---------------------------------------------------------

good_sample = good_samples[0]

defect_sample = defect_samples[0]


clean_good_image = Image.open(
    good_sample["image_path"]
).convert("RGB")


noisy_good_image = apply_noise(
    clean_good_image,
    std=20
)


defect_image = Image.open(
    defect_sample["image_path"]
).convert("RGB")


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
# 4. Function to create patch anomaly map
# ---------------------------------------------------------

def get_anomaly_map(image):

    features = extractor.extract_patch_features_from_image(
        image
    )

    result = detector.score(features)

    patch_scores = result["patch_scores"]

    print(
        "Patch score shape:",
        patch_scores.shape
    )

    # DINO currently gives us 256 patches.
    #
    # 256 = 16 × 16
    #
    # So we reshape the 256 scores into a 16 × 16 grid.

    anomaly_map = patch_scores.reshape(
        16,
        16
    )

    return anomaly_map.numpy()


# ---------------------------------------------------------
# 5. Generate anomaly maps
# ---------------------------------------------------------

clean_map = get_anomaly_map(
    clean_good_image
)


noise_map = get_anomaly_map(
    noisy_good_image
)


defect_map = get_anomaly_map(
    defect_image
)


# ---------------------------------------------------------
# 6. Find common scale
# ---------------------------------------------------------

all_maps = [
    clean_map,
    noise_map,
    defect_map
]


minimum_score = min(
    anomaly_map.min()
    for anomaly_map in all_maps
)


maximum_score = max(
    anomaly_map.max()
    for anomaly_map in all_maps
)


# ---------------------------------------------------------
# 7. Create visualization
# ---------------------------------------------------------

fig, axes = plt.subplots(
    2,
    3,
    figsize=(12, 8)
)


# Original images

axes[0, 0].imshow(
    clean_good_image
)

axes[0, 0].set_title(
    "Clean Good Bottle"
)


axes[0, 1].imshow(
    noisy_good_image
)

axes[0, 1].set_title(
    "Noisy Good Bottle"
)


axes[0, 2].imshow(
    defect_image
)

axes[0, 2].set_title(
    f"Real Defect: {defect_sample['defect_type']}"
)


# Anomaly maps

image_1 = axes[1, 0].imshow(
    clean_map,
    vmin=minimum_score,
    vmax=maximum_score
)

axes[1, 0].set_title(
    "Clean Anomaly Map"
)


axes[1, 1].imshow(
    noise_map,
    vmin=minimum_score,
    vmax=maximum_score
)

axes[1, 1].set_title(
    "Noise Anomaly Map"
)


axes[1, 2].imshow(
    defect_map,
    vmin=minimum_score,
    vmax=maximum_score
)

axes[1, 2].set_title(
    "Defect Anomaly Map"
)


# Remove axis numbers

for ax in axes.flat:
    ax.axis("off")


# Shared color bar

fig.colorbar(
    image_1,
    ax=axes,
    fraction=0.025,
    pad=0.04,
    label="Patch anomaly score"
)


plt.suptitle(
    "DINO Nearest-Normal Patch Anomaly Maps"
)


# ---------------------------------------------------------
# 8. Save figure
# ---------------------------------------------------------

output_path = (
    "results/figures/"
    "clean_noise_defect_anomaly_maps.png"
)


plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)


print(
    "\nFigure saved to:",
    output_path
)


plt.show()