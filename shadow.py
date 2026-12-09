"""Shadow detection in HSV space.

A cast shadow makes a surface darker but (mostly) keeps its color. So a pixel
is classified as shadow when, compared to the background, it is:
  * darker, but not black (brightness ratio inside a range),
  * almost the same hue, and
  * almost the same saturation.

A real object usually changes hue and/or saturation, so it is NOT flagged.
Known limitation: a dark, unsaturated (gray/black) object on a gray background
looks exactly like a shadow and may be removed.
"""

from __future__ import annotations

import cv2
import numpy as np

from config import DetectionConfig


def detect_shadows(background: np.ndarray, frame: np.ndarray, config: DetectionConfig) -> np.ndarray:
    """Return a binary mask (255 = shadow) for two same-sized BGR images."""
    bg_hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
    fr_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    bg_h, bg_s, bg_v = (bg_hsv[..., i].astype(np.int16) for i in range(3))
    fr_h, fr_s, fr_v = (fr_hsv[..., i].astype(np.int16) for i in range(3))

    # Brightness ratio: shadows are darker than the background, but not black.
    ratio = fr_v / np.maximum(bg_v, 1)
    darker = (ratio >= config.shadow_value_min) & (ratio <= config.shadow_value_max)

    # Hue is circular (0-179 in OpenCV), so use the shortest distance around the circle.
    hue_diff = np.abs(fr_h - bg_h)
    hue_diff = np.minimum(hue_diff, 180 - hue_diff)
    low_saturation = (bg_s < config.shadow_min_saturation) & (fr_s < config.shadow_min_saturation)
    same_hue = (hue_diff <= config.shadow_hue_tolerance) | low_saturation

    same_saturation = np.abs(fr_s - bg_s) <= config.shadow_saturation_tolerance

    return ((darker & same_hue & same_saturation).astype(np.uint8)) * 255
