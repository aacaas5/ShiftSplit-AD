import numpy as np
from PIL import Image
from data.shifts import apply_blur, apply_brightness, apply_noise, compose_shifts


def test_shifts_and_composition():
    image=Image.fromarray(np.full((8,8,3),100,dtype=np.uint8)); rng=np.random.default_rng(1)
    assert np.asarray(apply_noise(image,10,rng)).shape==(8,8,3)
    transform=compose_shifts(lambda x:apply_brightness(x,1.2),lambda x:apply_blur(x,1))
    assert np.asarray(transform(image)).shape==(8,8,3)
