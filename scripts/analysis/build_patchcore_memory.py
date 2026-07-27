from pathlib import Path

import torch

from baselines.patchcore import DINOPatchCore


NORMAL_MEMORY_PATH = Path(
    "results/normal_memory.pt"
)

PATCHCORE_MEMORY_PATH = Path(
    "results/patchcore_memory.pt"
)


def main():

    print(
        "Loading full normal memory..."
    )

    normal_memory = torch.load(
        NORMAL_MEMORY_PATH,
        map_location="cpu",
    )


    print(
        "Normal memory shape:",
        normal_memory.shape
    )


    patchcore = DINOPatchCore(
        coreset_fraction=0.01,
        projection_dim=64,
        seed=42,
    )


    print()
    print(
        "Building PatchCore-style coreset..."
    )


    coreset = patchcore.build_memory(
        normal_memory
    )


    print()
    print(
        "Coreset shape:",
        coreset.shape
    )


    patchcore.save_memory(
        PATCHCORE_MEMORY_PATH
    )


    print()
    print(
        "Saved PatchCore memory to:"
    )

    print(
        PATCHCORE_MEMORY_PATH
    )


if __name__ == "__main__":
    main()