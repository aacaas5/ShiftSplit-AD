from pathlib import Path


class AeBADSDataset:
    IMAGE_EXTENSIONS = {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
    }

    def __init__(
        self,
        root="datasets/aebad/AeBAD/AeBAD/AeBAD_S",
    ):
        self.root = Path(root)

        self.train_good_dir = (
            self.root
            / "train"
            / "good"
        )

        self.test_dir = (
            self.root
            / "test"
        )

        self.ground_truth_dir = (
            self.root
            / "ground_truth"
        )

        self._check_structure()

    def _check_structure(self):
        if not self.root.exists():
            raise FileNotFoundError(
                f"AeBAD-S root not found: {self.root}"
            )

        if not self.train_good_dir.exists():
            raise FileNotFoundError(
                f"Missing train/good folder: {self.train_good_dir}"
            )

        if not self.test_dir.exists():
            raise FileNotFoundError(
                f"Missing test folder: {self.test_dir}"
            )

    def _find_images(self, folder):
        images = []

        for path in folder.rglob("*"):

            if not path.is_file():
                continue

            # Ignore macOS metadata files such as:
            # ._IMG_7287.png
            if path.name.startswith("._"):
                continue

            # Ignore other hidden files such as .DS_Store
            if path.name.startswith("."):
                continue

            if path.suffix.lower() in self.IMAGE_EXTENSIONS:
                images.append(path)

        return sorted(images)

    def get_train_images(self):
        return self._find_images(
            self.train_good_dir
        )

    def get_test_samples(self):
        samples = []

        for condition_dir in sorted(
            self.test_dir.iterdir()
        ):

            if not condition_dir.is_dir():
                continue

            if condition_dir.name.startswith("."):
                continue

            defect_type = condition_dir.name

            image_paths = self._find_images(
                condition_dir
            )

            for image_path in image_paths:

                label = (
                    0
                    if defect_type == "good"
                    else 1
                )

                samples.append(
                    {
                        "image_path": image_path,
                        "label": label,
                        "defect_type": defect_type,
                    }
                )

        return samples

    def summary(self):
        train_images = self.get_train_images()
        test_samples = self.get_test_samples()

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

        defect_types = sorted(
            set(
                sample["defect_type"]
                for sample in defect_samples
            )
        )

        print("============================================")
        print("AeBAD-S DATASET")
        print("============================================")
        print("Train good:", len(train_images))
        print("Test good:", len(good_samples))
        print("Test defects:", len(defect_samples))
        print("Total test:", len(test_samples))
        print("Defect types:", defect_types)
