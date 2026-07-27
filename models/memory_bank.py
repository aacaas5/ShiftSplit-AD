from pathlib import Path
import torch
from tqdm import tqdm


class NormalMemoryBank:
    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor
        self.features = None

    def build(self, image_paths):
        all_features = []

        print(f"Building memory bank from {len(image_paths)} normal images...")

        for image_path in tqdm(image_paths):
            patch_features = self.feature_extractor.extract_patch_features(
                str(image_path)
            )

            patch_features = patch_features.detach().cpu()

            all_features.append(patch_features)

        self.features = torch.cat(all_features, dim=0)

        print("Memory bank built.")
        print("Memory bank shape:", self.features.shape)

        return self.features

    def save(self, save_path="results/normal_memory.pt"):
        if self.features is None:
            raise ValueError("Memory bank has not been built yet.")

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(self.features, save_path)

        print(f"Memory bank saved to: {save_path}")

    def load(self, load_path="results/normal_memory.pt"):
        self.features = torch.load(load_path, map_location="cpu")

        print("Memory bank loaded.")
        print("Memory bank shape:", self.features.shape)

        return self.features