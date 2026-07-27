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
# 3. Select examples
# ---------------------------------------------------------

good_sample = good_samples[0]
defect_sample = defect_samples[0]

clean_good = Image.open(
    good_sample["image_path"]
).convert("RGB")

noisy_good = apply_noise(
    clean_good,
    std=20
)

real_defect = Image.open(
    defect_sample["image_path"]
).convert("RGB")


# ---------------------------------------------------------
# 4. Load DINO and memory
# ---------------------------------------------------------

extractor = DINOFeatureExtractor()

memory = torch.load(
    "results/normal_memory.pt",
    map_location="cpu"
)

detector = DINONearestNeighbor(memory)


# ---------------------------------------------------------
# 5. Get patch anomaly scores
# ---------------------------------------------------------

def get_patch_scores(image):

    features = extractor.extract_patch_features_from_image(
        image
    )

    result = detector.score(features)

    return result["patch_scores"].detach().cpu()


clean_scores = get_patch_scores(clean_good)
noise_scores = get_patch_scores(noisy_good)
defect_scores = get_patch_scores(real_defect)


# ---------------------------------------------------------
# 6. Spatial concentration calculation
# ---------------------------------------------------------

def analyze_concentration(scores):

    # Square the patch scores
    energy = scores ** 2

    # Sort from biggest anomaly patch to smallest
    sorted_energy, _ = torch.sort(
        energy,
        descending=True
    )

    total_energy = sorted_energy.sum()

    cumulative_energy = torch.cumsum(
        sorted_energy,
        dim=0
    ) / total_energy

    return cumulative_energy.numpy()


clean_curve = analyze_concentration(
    clean_scores
)

noise_curve = analyze_concentration(
    noise_scores
)

defect_curve = analyze_concentration(
    defect_scores
)


# ---------------------------------------------------------
# 7. Number of patches needed for a target amount of energy
# ---------------------------------------------------------

def patches_for_energy(
    cumulative_energy,
    target
):

    index = np.argmax(
        cumulative_energy >= target
    )

    return index + 1


for name, curve in [
    ("clean", clean_curve),
    ("noise", noise_curve),
    ("defect", defect_curve),
]:

    k50 = patches_for_energy(
        curve,
        0.50
    )

    k80 = patches_for_energy(
        curve,
        0.80
    )

    k90 = patches_for_energy(
        curve,
        0.90
    )

    print(
        f"{name:8s} "
        f"50% energy = {k50:3d} patches, "
        f"80% energy = {k80:3d} patches, "
        f"90% energy = {k90:3d} patches"
    )


# ---------------------------------------------------------
# 8. Plot concentration curves
# ---------------------------------------------------------

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    clean_curve,
    label="Clean Good"
)

plt.plot(
    noise_curve,
    label="Noisy Good"
)

plt.plot(
    defect_curve,
    label="Real Defect"
)

plt.axhline(
    0.80,
    linestyle="--",
    label="80% energy"
)

plt.xlabel(
    "Number of highest-scoring patches"
)

plt.ylabel(
    "Cumulative anomaly energy"
)

plt.title(
    "Spatial Concentration of Patch Anomaly Energy"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "results/figures/spatial_concentration.png",
    dpi=300
)

plt.show()