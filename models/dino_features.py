import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class DINOFeatureExtractor:
    def __init__(self, model_name="facebook/dinov2-small"):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Using device: {self.device}")

        self.processor = AutoImageProcessor.from_pretrained(
            model_name
        )

        self.model = AutoModel.from_pretrained(
            model_name
        )

        self.model.to(self.device)
        self.model.eval()

    def extract_patch_features_from_image(self, image):
        image = image.convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = self.model(**inputs)

        features = outputs.last_hidden_state

        patch_features = features[:, 1:, :]

        return patch_features.squeeze(0)

    def extract_patch_features(self, image_path):
        image = Image.open(image_path).convert("RGB")

        return self.extract_patch_features_from_image(
            image
        )