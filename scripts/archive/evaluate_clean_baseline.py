import torch
import numpy as np

from data.datasets import MVTecBottleDataset
from models.dino_features import DINOFeatureExtractor
from baselines.dino_knn import DINONearestNeighbor
from evaluation.metrics import calculate_auroc


# ---------------------------------------------------------
# 1. Load the MVTec bottle dataset
# ---------------------------------------------------------

dataset = MVTecBottleDataset()

test_samples = dataset.get_test_samples()

print("Number of test images:", len(test_samples))


# ---------------------------------------------------------
# 2. Load DINOv2 feature extractor
# ---------------------------------------------------------

extractor = DINOFeatureExtractor()


# ---------------------------------------------------------
# 3. Load the normal memory bank
# ---------------------------------------------------------

memory = torch.load(
    "results/normal_memory.pt",
    map_location="cpu"
)


# ---------------------------------------------------------
# 4. Create the nearest-neighbour anomaly detector
# ---------------------------------------------------------

detector = DINONearestNeighbor(memory)


# ---------------------------------------------------------
# 5. Lists for storing results
# ---------------------------------------------------------

good_scores = []
defect_scores = []

all_labels = []
all_scores = []


# ---------------------------------------------------------
# 6. Evaluate every test image
# ---------------------------------------------------------

for index, sample in enumerate(test_samples):

    # Extract DINO patch features
    features = extractor.extract_patch_features(
        str(sample["image_path"])
    )

    # Compare test patches with the normal memory bank
    result = detector.score(features)

    # One anomaly score for every patch
    patch_scores = result["patch_scores"]

    # Use the most suspicious patch as the image-level score
    image_score = patch_scores.max().item()

    # Save label and score for AUROC calculation
    all_labels.append(sample["label"])
    all_scores.append(image_score)

    # Separate good and defective scores for summary statistics
    if sample["label"] == 0:

        good_scores.append(image_score)

        label_name = "GOOD"

    else:

        defect_scores.append(image_score)

        label_name = "DEFECT"

    # Print result for this image
    print(
        f"{index + 1:02d}/{len(test_samples)} "
        f"{label_name:6s} "
        f"{sample['defect_type']:15s} "
        f"score={image_score:.4f}"
    )


# ---------------------------------------------------------
# 7. Calculate AUROC
# ---------------------------------------------------------

auroc = calculate_auroc(
    all_labels,
    all_scores
)


# ---------------------------------------------------------
# 8. Print summary
# ---------------------------------------------------------

print("\n==============================")
print("SUMMARY")
print("==============================")

print("Number of good images:", len(good_scores))
print("Number of defective images:", len(defect_scores))


print("\nGOOD")

print(
    "Mean score:",
    np.mean(good_scores)
)

print(
    "Min score:",
    np.min(good_scores)
)

print(
    "Max score:",
    np.max(good_scores)
)


print("\nDEFECTIVE")

print(
    "Mean score:",
    np.mean(defect_scores)
)

print(
    "Min score:",
    np.min(defect_scores)
)

print(
    "Max score:",
    np.max(defect_scores)
)


print("\n==============================")
print("DETECTION PERFORMANCE")
print("==============================")

print(
    f"Image-level AUROC: {auroc:.4f}"
)