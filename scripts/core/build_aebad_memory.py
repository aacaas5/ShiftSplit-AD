from pathlib import Path

import torch

from data.aebad_dataset import AeBADSDataset
from models.dino_features import DINOFeatureExtractor


OUTPUT_PATH = Path(
    "results/memory_banks/aebad_s.pt"
)


def main():

    dataset = AeBADSDataset()

    train_images = dataset.get_train_images()

    print(
        "AeBAD-S normal training images:",
        len(train_images)
    )

    extractor = DINOFeatureExtractor()

    all_features = []

    for index, image_path in enumerate(
        train_images
    ):

        features = (
            extractor.extract_patch_features(
                image_path
            )
        )

        features = (
            features
            .detach()
            .cpu()
        )

        all_features.append(
            features
        )

        print(
            f"{index + 1:04d}/"
            f"{len(train_images)} "
            f"{image_path.name}"
        )

    memory_bank = torch.cat(
        all_features,
        dim=0
    )

    print()
    print(
        "AeBAD-S memory shape:",
        memory_bank.shape
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        memory_bank,
        OUTPUT_PATH
    )

    print(
        "Saved to:",
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()
