"""Global brightness compensation.

Cameras with auto-exposure change their gain when something enters the scene,
which brightens or darkens the WHOLE image. Compared to a fixed background this
looks like a huge change, especially on bright surfaces. We estimate a linear
model  background ≈ gain * frame + offset  from the pixels that did not change,
and apply it to the frame before the difference is computed.

The fit is robust: pixels that disagree with the model (i.e. real objects) are
rejected and the model is refitted, so objects do not bias the estimate much.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

GAIN_RANGE = (0.5, 2.0)        # Refuse corrections outside these limits
OFFSET_RANGE = (-60.0, 60.0)


def _to_gray_samples(image: np.ndarray, step: int) -> np.ndarray:
    small = np.ascontiguousarray(image[::step, ::step])
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return small.astype(np.float32).ravel()


def estimate_brightness_transform(
    background: np.ndarray,
    frame: np.ndarray,
    max_samples: int = 20000,
    iterations: int = 3,
) -> Tuple[float, float]:
    """Return (gain, offset) such that  gain * frame + offset  matches the background.

    Returns the identity (1.0, 0.0) when the fit is unreliable.
    """
    step = max(1, int(np.sqrt(background.shape[0] * background.shape[1] / max_samples)))
    x = _to_gray_samples(frame, step)        # what we observe now
    y = _to_gray_samples(background, step)   # what it should look like
    inliers = np.ones(x.shape, dtype=bool)
    gain, offset = 1.0, 0.0

    for _ in range(iterations):
        # Need enough pixels, and enough brightness spread to tell gain from offset.
        if inliers.sum() < 0.2 * x.size or np.ptp(x[inliers]) < 20:
            return 1.0, 0.0
        gain, offset = (float(v) for v in np.polyfit(x[inliers], y[inliers], 1))
        residual = y - (gain * x + offset)
        centre = np.median(residual[inliers])
        sigma = max(1.4826 * np.median(np.abs(residual[inliers] - centre)), 2.0)
        inliers = np.abs(residual) < 2.5 * sigma

    gain = float(np.clip(gain, *GAIN_RANGE))
    offset = float(np.clip(offset, *OFFSET_RANGE))
    if abs(gain - 1.0) < 0.01 and abs(offset) < 1.0:
        return 1.0, 0.0
    return gain, offset


def apply_brightness_transform(image: np.ndarray, gain: float, offset: float) -> np.ndarray:
    """Apply  gain * pixel + offset  to every channel using a lookup table (fast, saturating)."""
    if gain == 1.0 and offset == 0.0:
        return image
    table = np.clip(np.arange(256, dtype=np.float32) * gain + offset, 0, 255).astype(np.uint8)
    return cv2.LUT(image, table)
