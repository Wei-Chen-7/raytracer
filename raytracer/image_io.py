"""Saving rendered images."""

from __future__ import annotations

import os

import numpy as np
from PIL import Image


def save_png(image: np.ndarray, path: str, gamma: float = 1.0) -> None:
    """Save a ``(H, W, 3)`` float image in [0, 1] as a PNG.

    ``gamma`` > 1 applies gamma encoding (use ~2.2 for the path tracer's
    linear radiance output; the Whitted renderer's output is already
    display-ready).
    """
    img = np.clip(image, 0.0, 1.0)
    if gamma != 1.0:
        img = img ** (1.0 / gamma)
    data = (img * 255.0 + 0.5).astype(np.uint8)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    Image.fromarray(data).save(path)
