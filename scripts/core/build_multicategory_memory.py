from pathlib import Path

import torch

from data.datasets import MVTecDataset
from models.dino_features import DINOFeatureExtractor


CATEGORIES = [
    "bottle",
    "cable",
    "hazelnut",
    "metal_nut",
    "wood",
]

OUTPUT_DIR = Path(
    "results/memory_banks"
)


def build_category_memory(
    category,
    extractor,
):
    """
    Build one normal DINO patch memory bank
    for one MVTec category.
    """

    print()
    print(
        "============================================"
    )

    print(
        f"BUILDING MEMORY: {category.upper()}"
    )

    print(
        "============================================"
    )


    dataset = MVTecDataset(
        root="datasets/mvtec",
        category=category,
    )


    train_images = (
        dataset.get_train_images()
    )


    print(
        "Training normal images:",
        len(train_images)
    )


    all_features = []


    for index, image_path in enumerate(
        train_images
    ):

        features = (
            extractor.extract_patch_features(
                image_path
            )
        )


        # Move to CPU so GPU memory does not
        # keep growing during the loop.
        features = (
            features
            .detach()
            .cpu()
        )


        all_features.append(
            features
        )


        print(
            f"{index + 1:03d}/"
            f"{len(train_images)} "
            f"{image_path.name}"
        )


    # --------------------------------------------------------
    # Concatenate all patches
    # --------------------------------------------------------

    memory_bank = torch.cat(
        all_features,
        dim=0,
    )


    print()
    print(
        "Memory shape:",
        memory_bank.shape
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    output_path = (
        OUTPUT_DIR
        /
        f"{category}.pt"
    )


    torch.save(
        memory_bank,
        output_path,
    )


    print(
        "Saved to:",
        output_path
    )


    return memory_bank


def main():

    # --------------------------------------------------------
    # Load DINO only ONCE
    # --------------------------------------------------------

    extractor = (
        DINOFeatureExtractor()
    )


    # --------------------------------------------------------
    # Build every category memory
    # --------------------------------------------------------

    for category in CATEGORIES:

        build_category_memory(
            category,
            extractor,
        )


    print()
    print()
    print(
        "============================================"
    )

    print(
        "ALL CATEGORY MEMORY BANKS COMPLETE"
    )

    print(
        "============================================"
    )


    for category in CATEGORIES:

        path = (
            OUTPUT_DIR
            /
            f"{category}.pt"
        )

        memory = torch.load(
            path,
            map_location="cpu",
        )

        print(
            f"{category:12s} "
            f"{tuple(memory.shape)}"
        )


if __name__ == "__main__":
    main()