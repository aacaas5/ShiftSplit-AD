from pathlib import Path
import hashlib
import numpy as np
import torch
from PIL import Image

from baselines.dino_knn import DINONearestNeighbor
from data.datasets import MVTecDataset
from data.shifts import apply_blur, apply_brightness, apply_contrast, apply_noise
from evaluation.metrics import percentile_image_score, top_k_image_score
from models.shiftsplit import ShiftSplit
from utils.cache import TensorCache
from utils.reproducibility import set_seed


def make_shift(name, severity=None, seed=42):
    if name == "clean":
        return lambda image: image
    if name == "brightness":
        return lambda image: apply_brightness(image, float(severity))
    if name == "contrast":
        return lambda image: apply_contrast(image, float(severity))
    if name == "blur":
        return lambda image: apply_blur(image, float(severity))
    if name == "noise":
        rng = np.random.default_rng(seed)
        return lambda image: apply_noise(image, float(severity), rng=rng)
    raise ValueError(f"Unknown shift: {name}")


def image_score(patch_scores, rule="max"):
    if rule == "max":
        return float(torch.as_tensor(patch_scores).max().item())
    if rule.startswith("top"):
        return top_k_image_score(patch_scores, int(rule.split("-")[1]))
    if rule.startswith("p"):
        return percentile_image_score(patch_scores, float(rule[1:]))
    raise ValueError(f"Unknown image scoring rule: {rule}")


class ExperimentContext:
    def __init__(self, config_path="configs/shiftsplit_bottle.yaml", force_recompute=False):
        from models.dino_features import DINOFeatureExtractor
        from utils.config import load_config
        self.config = load_config(config_path)
        set_seed(self.config["seed"])
        self.dataset = MVTecDataset(self.config["dataset_root"], self.config["category"])
        self.extractor = DINOFeatureExtractor(self.config["model_name"])
        memory = torch.load(self.config["memory_bank_path"], map_location="cpu")
        self.detector = DINONearestNeighbor(memory)
        device = None if self.config.get("device") == "auto" else self.config.get("device")
        self.shiftsplit = ShiftSplit(
            self.config["lambda_low_rank"], self.config["lambda_sparse"],
            self.config["num_iterations"], device=device,
        )
        self.cache = TensorCache(self.config.get("cache_dir", "results/cache"))
        self.force_recompute = force_recompute

    def samples(self):
        samples = self.dataset.get_test_samples()
        return [s for s in samples if s["label"] == 0], [s for s in samples if s["label"] == 1]

    def residual(self, sample, condition="clean", severity=None, seed=None, transform=None):
        cache_condition = f"{condition}_{severity}_seed{seed}"
        cache_path = self.cache.path(self.config["category"], cache_condition,
                                     self.config["model_name"], sample["image_path"])
        if not self.force_recompute:
            cached = self.cache.load(cache_path)
            if cached is not None:
                return cached
        image = Image.open(sample["image_path"]).convert("RGB")
        if transform is None:
            base_seed = self.config["seed"] if seed is None else seed
            image_digest = hashlib.sha1(str(sample["image_path"]).encode()).digest()
            image_seed = (base_seed + int.from_bytes(image_digest[:4], "little")) % (2 ** 32)
            transform = make_shift(condition, severity, image_seed)
        result = self.detector.score(self.extractor.extract_patch_features_from_image(transform(image)))
        residual = result["residuals"].cpu()
        self.cache.save(residual, cache_path)
        return residual

    def components(self, residual, model=None):
        result = (model or self.shiftsplit).decompose(residual)
        result["E"] = result["R"] - result["L"] - result["S"]
        return result

    def scores(self, residual, rule="max", model=None):
        components = self.components(residual, model)
        raw_patches = torch.linalg.vector_norm(components["R"], dim=1)
        sparse_patches = torch.linalg.vector_norm(components["S"], dim=1)
        return image_score(raw_patches, rule), image_score(sparse_patches, rule), components


def add_common_arguments(parser):
    parser.add_argument("--config", default="configs/shiftsplit_bottle.yaml")
    parser.add_argument("--force-recompute", action="store_true")
