"""Create the large test images used by verify.py and benchmark.py.

They are too big to keep in git, so run this once after cloning:
    python tests/make_images.py
"""
import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES = os.path.join(ROOT, "images")
os.makedirs(IMAGES, exist_ok=True)

rng = np.random.default_rng(1)
H, W = 4000, 6000
y, x = np.mgrid[0:H, 0:W]
# smooth colour gradients + noise, so the blur is easy to see
base = np.stack([128 + 100 * np.sin(x / 300),
                 128 + 100 * np.cos(y / 250),
                 128 + 80 * np.sin((x + y) / 400)], -1)
img = np.clip(base + rng.normal(0, 40, base.shape), 0, 255).astype(np.uint8)

Image.fromarray(img).save(os.path.join(IMAGES, "large_6000x4000.png"))
Image.fromarray(img[:, :, 0]).convert("L").save(os.path.join(IMAGES, "gray_6000x4000.png"))
Image.fromarray(img[:7, :13]).save(os.path.join(IMAGES, "tiny_13x7.png"))
print("Created large_6000x4000.png, gray_6000x4000.png, tiny_13x7.png in images/")
