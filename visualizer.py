"""Rendering of detection results. Supports two output modes."""

from __future__ import annotations

from enum import Enum

import cv2
import numpy as np

from config import VisualConfig
from detector import DetectionResult
from utils import draw_text


class Mode(str, Enum):
    """Output modes the user can choose between."""

    DETECTION = "detection"   # Contours + bounding boxes drawn on the original frame
    MASKING = "masking"       # Only the foreground is kept, the rest is filled

    def toggle(self) -> "Mode":
        return Mode.MASKING if self is Mode.DETECTION else Mode.DETECTION


def render(
    frame: np.ndarray,
    result: DetectionResult,
    mode: Mode,
    config: VisualConfig,
) -> np.ndarray:
    """Render `result` on top of `frame` according to the selected mode."""
    if mode is Mode.DETECTION:
        return _render_detection(frame, result, config)
    return _render_masking(frame, result, config)


def _render_detection(frame: np.ndarray, result: DetectionResult, cfg: VisualConfig) -> np.ndarray:
    output = frame.copy()
    for index, detection in enumerate(result.detections, start=1):
        x, y, w, h = detection.bbox
        cv2.drawContours(output, [detection.contour], -1, cfg.contour_color, cfg.line_thickness)
        cv2.rectangle(output, (x, y), (x + w, y + h), cfg.bbox_color, cfg.line_thickness)
        label = f"#{index}  {int(detection.area)} px"
        draw_text(output, label, (x, max(y - 8, 15)), color=cfg.text_color)
    return output


def _render_masking(frame: np.ndarray, result: DetectionResult, cfg: VisualConfig) -> np.ndarray:
    output = np.empty_like(frame)
    output[:] = cfg.mask_background_color
    foreground = result.mask > 0
    output[foreground] = frame[foreground]
    return output


def render_debug(frame: np.ndarray, result: DetectionResult, max_width: int = 1280) -> np.ndarray:
    """2x2 diagnostic view: raw difference, changed pixels, shadow pixels, final mask.

    This makes it obvious WHY something was (not) detected, so parameters can be tuned
    by looking instead of guessing.
    """
    height, width = frame.shape[:2]
    half = (width // 2, height // 2)

    heat = cv2.applyColorMap(cv2.convertScaleAbs(result.diff, alpha=4.0), cv2.COLORMAP_INFERNO)
    panels = [
        ("Difference (x4)", heat),
        ("Changed pixels", cv2.cvtColor(result.change_mask, cv2.COLOR_GRAY2BGR)),
        ("Classified as shadow", cv2.cvtColor(result.shadow_mask, cv2.COLOR_GRAY2BGR)),
        ("Final mask", cv2.cvtColor(result.mask, cv2.COLOR_GRAY2BGR)),
    ]

    tiles = []
    for title, image in panels:
        tile = cv2.resize(image, half, interpolation=cv2.INTER_AREA)
        draw_text(tile, title, (8, 22), scale=0.6)
        tiles.append(tile)
    montage = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])

    if montage.shape[1] > max_width:
        factor = max_width / montage.shape[1]
        montage = cv2.resize(montage, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return montage
