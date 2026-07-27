import torch
import numpy as np
import matplotlib.pyplot as plt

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


# ---------------------------------------------------------
# 3. Select one good and one defective example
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
# 4. Load DINO and memory bank
# ---------------------------------------------------------

extractor = DINOFeatureExtractor()


memory = torch.load(
    "results/normal_memory.pt",
    map_location="cpu"
)


detector = DINONearestNeighbor(memory)


# ---------------------------------------------------------
# 5. Get residual matrix R
# ---------------------------------------------------------

def get_residual_matrix(image):

    features = extractor.extract_patch_features_from_image(
        image
    )

    result = detector.score(features)

    residuals = result["residuals"]

    return residuals.float()


clean_R = get_residual_matrix(
    clean_good_image
)

noise_R = get_residual_matrix(
    noisy_good_image
)

defect_R = get_residual_matrix(
    defect_image
)


print("Clean residual shape:", clean_R.shape)
print("Noise residual shape:", noise_R.shape)
print("Defect residual shape:", defect_R.shape)


# ---------------------------------------------------------
# 6. Compute singular values using SVD
# ---------------------------------------------------------

def compute_svd_info(R):

    singular_values = torch.linalg.svdvals(R)

    squared_values = singular_values ** 2

    total_energy = squared_values.sum()

    cumulative_energy = torch.cumsum(
        squared_values,
        dim=0
    ) / total_energy

    return (
        singular_values.cpu().numpy(),
        cumulative_energy.cpu().numpy()
    )


clean_sv, clean_energy = compute_svd_info(
    clean_R
)

noise_sv, noise_energy = compute_svd_info(
    noise_R
)

defect_sv, defect_energy = compute_svd_info(
    defect_R
)


# ---------------------------------------------------------
# 7. Helper: how many singular values explain X% energy?
# ---------------------------------------------------------

def components_for_energy(
    cumulative_energy,
    target=0.90
):

    index = np.argmax(
        cumulative_energy >= target
    )

    return index + 1


for name, energy in [
    ("clean", clean_energy),
    ("noise", noise_energy),
    ("defect", defect_energy),
]:

    k90 = components_for_energy(
        energy,
        target=0.90
    )

    k95 = components_for_energy(
        energy,
        target=0.95
    )

    print(
        f"{name:8s} "
        f"components for 90% energy = {k90}, "
        f"95% energy = {k95}"
    )


# ---------------------------------------------------------
# 8. Plot singular values
# ---------------------------------------------------------

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    clean_sv,
    label="Clean Good"
)

plt.plot(
    noise_sv,
    label="Noisy Good"
)

plt.plot(
    defect_sv,
    label="Real Defect"
)

plt.xlabel(
    "Singular value index"
)

plt.ylabel(
    "Singular value"
)

plt.title(
    "Residual Matrix Singular Values"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "results/figures/residual_singular_values.png",
    dpi=300
)

plt.show()


# ---------------------------------------------------------
# 9. Plot cumulative energy
# ---------------------------------------------------------

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    clean_energy,
    label="Clean Good"
)

plt.plot(
    noise_energy,
    label="Noisy Good"
)

plt.plot(
    defect_energy,
    label="Real Defect"
)

plt.axhline(
    y=0.90,
    linestyle="--",
    label="90% energy"
)

plt.xlabel(
    "Number of singular components"
)

plt.ylabel(
    "Cumulative energy fraction"
)

plt.title(
    "Residual Matrix Cumulative Energy"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "results/figures/residual_cumulative_energy.png",
    dpi=300
)

plt.show()