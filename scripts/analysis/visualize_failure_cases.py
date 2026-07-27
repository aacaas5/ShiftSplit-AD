from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image

from baselines.dino_knn import DINONearestNeighbor
from data.datasets import MVTecBottleDataset
from data.shifts import apply_noise
from models.dino_features import DINOFeatureExtractor
from models.shiftsplit import ShiftSplit


SEED = 42
NOISE_STD = 20

LAMBDA_LOW_RANK = 10.0
LAMBDA_SPARSE = 8.0
NUM_ITERATIONS = 20

MEMORY_PATH = Path(
    "results/normal_memory.pt"
)

OUTPUT_DIR = Path(
    "results/figures/failure_cases"
)


def matrix_to_patch_scores(matrix):
    """
    Convert [256, 384] matrix into
    one L2 score per patch.
    """

    return torch.linalg.vector_norm(
        matrix,
        ord=2,
        dim=1
    )


def patch_scores_to_map(
    patch_scores,
    height,
    width
):
    """
    Convert 256 scores -> 16x16 map
    -> original image resolution.
    """

    patch_map = patch_scores.reshape(
        1,
        1,
        16,
        16
    )

    resized = torch.nn.functional.interpolate(
        patch_map,
        size=(height, width),
        mode="bilinear",
        align_corners=False
    )

    return (
        resized
        .squeeze()
        .detach()
        .cpu()
        .numpy()
    )


def load_mask(
    mask_path,
    width,
    height
):
    if mask_path is None:
        return np.zeros(
            (height, width),
            dtype=np.float32
        )

    mask = Image.open(
        mask_path
    ).convert("L")

    mask = mask.resize(
        (width, height),
        Image.Resampling.NEAREST
    )

    return (
        np.array(mask) > 0
    ).astype(np.float32)


def get_components(
    image,
    extractor,
    detector,
    shiftsplit
):
    features = (
        extractor.extract_patch_features_from_image(
            image
        )
    )

    result = detector.score(
        features
    )

    R = result["residuals"]

    split = shiftsplit.decompose(
        R
    )

    L = split["L"]
    S = split["S"]

    E = R - L - S

    return R, L, S, E


def visualize_sample(
    image,
    mask,
    R,
    L,
    S,
    E,
    title,
    save_path
):
    width, height = image.size

    matrices = [
        ("Raw R", R),
        ("Low-rank L", L),
        ("Sparse S", S),
        ("Error E", E),
    ]

    maps = []

    for name, matrix in matrices:
        scores = matrix_to_patch_scores(
            matrix
        )

        anomaly_map = patch_scores_to_map(
            scores,
            height,
            width
        )

        maps.append(
            (name, anomaly_map)
        )

    fig, axes = plt.subplots(
        1,
        6,
        figsize=(20, 4)
    )

    axes[0].imshow(image)
    axes[0].set_title("Original")

    axes[1].imshow(
        mask,
        cmap="gray"
    )
    axes[1].set_title(
        "Ground Truth"
    )

    for axis_index, (
        name,
        anomaly_map
    ) in enumerate(
        maps,
        start=2
    ):
        axes[axis_index].imshow(
            anomaly_map,
            cmap="inferno"
        )

        axes[axis_index].set_title(
            name
        )

    for axis in axes:
        axis.axis("off")

    fig.suptitle(
        title
    )

    plt.tight_layout()

    save_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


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

    extractor = DINOFeatureExtractor()

    memory = torch.load(
        MEMORY_PATH,
        map_location="cpu"
    )

    detector = DINONearestNeighbor(
        memory
    )

    shiftsplit = ShiftSplit(
        lambda_low_rank=LAMBDA_LOW_RANK,
        lambda_sparse=LAMBDA_SPARSE,
        num_iterations=NUM_ITERATIONS
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # ========================================================
    # 1. A few real defects
    # ========================================================

    selected_defects = [
        defect_samples[0],
        defect_samples[len(defect_samples) // 2],
        defect_samples[-1],
    ]


    for index, sample in enumerate(
        selected_defects
    ):

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")

        width, height = image.size

        mask = load_mask(
            sample["mask_path"],
            width,
            height
        )

        R, L, S, E = get_components(
            image,
            extractor,
            detector,
            shiftsplit
        )

        save_path = (
            OUTPUT_DIR
            /
            f"defect_{index + 1}_"
            f"{sample['defect_type']}.png"
        )

        visualize_sample(
            image,
            mask,
            R,
            L,
            S,
            E,
            title=(
                f"Defect: "
                f"{sample['defect_type']}"
            ),
            save_path=save_path
        )

        print(
            "Saved:",
            save_path
        )


    # ========================================================
    # 2. A noisy normal
    # ========================================================

    normal_sample = good_samples[0]

    clean_image = Image.open(
        normal_sample["image_path"]
    ).convert("RGB")

    np.random.seed(SEED)

    noisy_image = apply_noise(
        clean_image,
        std=NOISE_STD
    )

    width, height = noisy_image.size

    empty_mask = np.zeros(
        (height, width),
        dtype=np.float32
    )

    R, L, S, E = get_components(
        noisy_image,
        extractor,
        detector,
        shiftsplit
    )

    noisy_path = (
        OUTPUT_DIR
        /
        "noisy_normal.png"
    )

    visualize_sample(
        noisy_image,
        empty_mask,
        R,
        L,
        S,
        E,
        title="Noisy Normal",
        save_path=noisy_path
    )

    print(
        "Saved:",
        noisy_path
    )


    print()
    print(
        "Failure-case figures saved to:"
    )
    print(
        OUTPUT_DIR
    )


if __name__ == "__main__":
    main()