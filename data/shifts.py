from PIL import Image, ImageEnhance, ImageFilter
import numpy as np


def apply_brightness(image, factor=1.5):
    enhancer = ImageEnhance.Brightness(image)
    return enhancer.enhance(factor)


def apply_contrast(image, factor=1.5):
    enhancer = ImageEnhance.Contrast(image)
    return enhancer.enhance(factor)


def apply_blur(image, radius=2):
    return image.filter(
        ImageFilter.GaussianBlur(radius=radius)
    )


def apply_noise(image, std=20, rng=None):
    array = np.array(image).astype(np.float32)

    generator = rng if rng is not None else np.random
    noise = generator.normal(
        loc=0.0,
        scale=std,
        size=array.shape
    )

    noisy = array + noise

    noisy = np.clip(
        noisy,
        0,
        255
    )

    return Image.fromarray(
        noisy.astype(np.uint8)
    )


def compose_shifts(*transformations):
    """Return a transform that applies the supplied transforms in order."""
    def composed(image):
        result = image
        for transformation in transformations:
            result = transformation(result)
        return result
    return composed
