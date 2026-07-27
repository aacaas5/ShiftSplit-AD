import hashlib
import re
from pathlib import Path
import torch


def safe_cache_name(*parts):
    text = "__".join(str(part) for part in parts)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    digest = hashlib.sha1(text.encode()).hexdigest()[:8]
    return f"{safe[:120]}__{digest}.pt"


class TensorCache:
    def __init__(self, root="results/cache"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, category, condition, model_name, image_path, kind="residual"):
        return self.root / safe_cache_name(category, condition, model_name, Path(image_path).as_posix(), kind)

    def load(self, path):
        return torch.load(path, map_location="cpu") if Path(path).exists() else None

    def save(self, value, path):
        torch.save(value, path)
