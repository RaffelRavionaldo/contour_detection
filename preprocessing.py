"""Preprocessing applied identically to the background and to every frame.

Both images MUST go through the same steps, otherwise the difference image
would contain artifacts caused by the pipeline instead of real changes.
"""

from __future__ import annotations

import cv2
import numpy as np


def preprocess(image: np.ndarray, blur_kernel: int) -> np.ndarray:
    """Return a Gaussian-blurred copy of the image (color is preserved).

    The blur suppresses sensor noise and tiny texture changes that are not
    objects. Color is kept on purpose: comparing in grayscale would miss
    objects whose luminance is similar to the background (e.g. a red object
    on a gray wall).
    """
    if blur_kernel > 1:
        return cv2.GaussianBlur(image, (blur_kernel, blur_kernel), 0)
    return image.copy()
