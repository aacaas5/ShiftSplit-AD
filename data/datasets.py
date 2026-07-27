from pathlib import Path
from PIL import Image

MVTEC_CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
    "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
    "transistor", "wood", "zipper",
)


class MVTecDataset:
    def __init__(self, root="datasets/mvtec", category="bottle"):
        if category not in MVTEC_CATEGORIES:
            raise ValueError(f"Unknown MVTec category: {category}")
        root = Path(root)
        self.root = root if root.name == category else root / category
        self.category = category
        if not self.root.exists():
            raise FileNotFoundError(
                f"MVTec category '{category}' was not found at {self.root}. "
                "Place the dataset there; it is not downloaded automatically."
            )

        self.train_good_dir = self.root / "train" / "good"
        self.test_dir = self.root / "test"
        self.ground_truth_dir = self.root / "ground_truth"

    def get_train_images(self):
        if not self.train_good_dir.exists():
            raise FileNotFoundError(f"Missing training directory: {self.train_good_dir}")
        image_paths = sorted(self.train_good_dir.glob("*.png"))
        return image_paths

    def get_test_samples(self):
        if not self.test_dir.exists():
            raise FileNotFoundError(f"Missing test directory: {self.test_dir}")
        samples = []

        for defect_dir in sorted(self.test_dir.iterdir()):
            if not defect_dir.is_dir():
                continue

            defect_type = defect_dir.name

            for image_path in sorted(defect_dir.glob("*.png")):

                if defect_type == "good":
                    label = 0
                    mask_path = None

                else:
                    label = 1

                    mask_path = (
                        self.ground_truth_dir
                        / defect_type
                        / f"{image_path.stem}_mask.png"
                    )

                samples.append(
                    {
                        "image_path": image_path,
                        "label": label,
                        "defect_type": defect_type,
                        "mask_path": mask_path,
                    }
                )

        return samples

    @staticmethod
    def load_mask(sample):
        if sample["mask_path"] is None:
            return None
        path = Path(sample["mask_path"])
        if not path.exists():
            raise FileNotFoundError(f"Missing ground-truth mask: {path}")
        return Image.open(path).convert("L")


class MVTecBottleDataset(MVTecDataset):
    def __init__(self, root="datasets/mvtec/bottle"):
        super().__init__(root=root, category="bottle")
