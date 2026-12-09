"""Core detection logic.

Pipeline: blur -> brightness compensation -> difference -> threshold -> morphology
          -> shadow removal -> shape cleanup -> contours -> area filter
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from background import BackgroundModel
from config import DetectionConfig
from exposure import apply_brightness_transform, estimate_brightness_transform
from preprocessing import preprocess
from shadow import detect_shadows

# Shape cleanup runs on a mask no wider than this. Large elliptical kernels are slow at
# full HD resolution (tens of ms per frame), and cleanup does not need pixel precision.
MAX_CLEANUP_WIDTH = 960

Zone = Tuple[int, int, int, int]   # x, y, width, height


@dataclass
class Detection:
    """A single detected object."""

    contour: np.ndarray
    bbox: Tuple[int, int, int, int]   # x, y, width, height
    area: float


@dataclass
class DetectionResult:
    """Everything produced for one frame."""

    mask: np.ndarray                  # Final clean binary mask (255 = object)
    diff: np.ndarray                  # Raw absolute difference (useful for debugging)
    detections: List[Detection]       # Sorted by area, largest first
    change_mask: np.ndarray           # Every pixel that changed (objects + shadows + small blobs);
                                      # used to protect the adaptive background
    shadow_mask: np.ndarray           # Changed pixels classified as shadow (debugging)
    brightness_gain: float = 1.0      # Estimated global brightness correction (debugging)
    brightness_offset: float = 0.0


class ContourDetector:
    """Detects foreground objects by comparing a frame to a background model."""

    def __init__(self, config: DetectionConfig) -> None:
        self.config = config
        # Runtime switches (toggled live); the frozen config only provides the defaults.
        self.remove_shadows = config.remove_shadows
        self.compensate_brightness = config.compensate_brightness
        self.ignore_zones: List[Zone] = []   # Rectangles whose changes are ignored

        self._kernels: Dict[int, np.ndarray] = {}
        self._keep_cache: Optional[Tuple[tuple, np.ndarray]] = None
        self._base_kernel = self._kernel(config.morph_kernel)

    def update_config(self, **changes) -> None:
        """Replace the (frozen) config with a modified copy; used by the live sliders."""
        self.config = replace(self.config, **changes)
        self._base_kernel = self._kernel(self.config.morph_kernel)

    def detect(self, background: BackgroundModel, frame: np.ndarray) -> DetectionResult:
        """Run the full pipeline on one frame."""
        if frame.shape[:2] != background.shape:
            raise ValueError(
                f"Frame size {frame.shape[:2]} does not match background size {background.shape}"
            )

        blurred = preprocess(frame, self.config.blur_kernel)

        gain, offset = 1.0, 0.0
        if self.compensate_brightness:
            gain, offset = estimate_brightness_transform(background.blurred, blurred)
            blurred = apply_brightness_transform(blurred, gain, offset)

        diff = self._difference(background.blurred, blurred)
        keep = self._keep_mask(diff.shape)
        if keep is not None:
            diff = cv2.bitwise_and(diff, keep)       # changes inside ignore zones count as nothing

        mask = self._clean(self._threshold(diff))
        change_mask = mask.copy()

        shadows = np.zeros_like(mask)
        if self.remove_shadows:
            shadows = detect_shadows(background.blurred, blurred, self.config)
            # Removing shadow pixels can leave thin slivers, so clean the mask again.
            mask = self._clean(cv2.bitwise_and(mask, cv2.bitwise_not(shadows)))

        mask = self._cleanup_shape(mask)
        detections = self._extract(mask)

        # Redraw the mask from the filtered contours only (this also fills holes), so objects
        # rejected by the area filter do not leak into the masking output.
        clean_mask = np.zeros_like(mask)
        if detections:
            cv2.drawContours(
                clean_mask, [d.contour for d in detections], -1, 255, thickness=cv2.FILLED
            )

        return DetectionResult(
            mask=clean_mask,
            diff=diff,
            detections=detections,
            change_mask=change_mask,
            shadow_mask=cv2.bitwise_and(shadows, change_mask),
            brightness_gain=gain,
            brightness_offset=offset,
        )

    # ------------------------------------------------------------------ steps

    @staticmethod
    def _difference(background: np.ndarray, frame: np.ndarray) -> np.ndarray:
        """Single-channel difference image.

        For color images the largest per-channel difference is used, so a change
        in any channel (B, G or R) is enough to flag a pixel.
        """
        diff = cv2.absdiff(background, frame)
        return diff.max(axis=2) if diff.ndim == 3 else diff

    def _threshold(self, diff: np.ndarray) -> np.ndarray:
        if self.config.use_otsu:
            _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, mask = cv2.threshold(diff, self.config.diff_threshold, 255, cv2.THRESH_BINARY)
        return mask

    def _clean(self, mask: np.ndarray) -> np.ndarray:
        cfg = self.config
        if cfg.open_iterations > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._base_kernel, iterations=cfg.open_iterations)
        if cfg.close_iterations > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._base_kernel, iterations=cfg.close_iterations)
        return mask

    def _cleanup_shape(self, mask: np.ndarray) -> np.ndarray:
        """Remove thin protrusions ("tails") and merge nearby fragments into one blob.

        Sizes are relative to the frame width, so the behavior does not depend on resolution.
        Wide frames are processed at reduced size for speed (see MAX_CLEANUP_WIDTH).
        """
        cfg = self.config
        if cfg.smooth_ratio <= 0 and cfg.merge_ratio <= 0:
            return mask

        height, width = mask.shape
        scale = min(1.0, MAX_CLEANUP_WIDTH / width)
        work = mask
        if scale < 1.0:
            work = cv2.resize(mask, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
            work = ((work > 127).astype(np.uint8)) * 255

        work_width = work.shape[1]
        work = self._morph(work, cv2.MORPH_OPEN, cfg.smooth_ratio * work_width)    # drop thin tails
        work = self._morph(work, cv2.MORPH_CLOSE, cfg.merge_ratio * work_width)    # merge fragments

        if scale < 1.0:
            work = cv2.resize(work, (width, height), interpolation=cv2.INTER_LINEAR)
            work = ((work > 127).astype(np.uint8)) * 255
        return work

    def _extract(self, mask: np.ndarray) -> List[Detection]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = mask.shape[0] * mask.shape[1]
        max_area = self.config.max_area_ratio * frame_area

        detections: List[Detection] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.config.min_area or area > max_area:
                continue
            detections.append(Detection(contour, cv2.boundingRect(contour), area))

        detections.sort(key=lambda d: d.area, reverse=True)
        return detections

    # ---------------------------------------------------------------- helpers

    def _kernel(self, size: int) -> np.ndarray:
        kernel = self._kernels.get(size)
        if kernel is None:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            self._kernels[size] = kernel
        return kernel

    def _morph(self, mask: np.ndarray, operation: int, size_px: float) -> np.ndarray:
        size = int(round(size_px))
        if size < 3:
            return mask                       # too small to have any effect
        if size % 2 == 0:
            size += 1
        return cv2.morphologyEx(mask, operation, self._kernel(size))

    def _keep_mask(self, shape: tuple) -> Optional[np.ndarray]:
        """255 where changes count, 0 inside the ignore zones (None if there are no zones)."""
        if not self.ignore_zones:
            return None
        key = (shape, tuple(self.ignore_zones))
        if self._keep_cache is None or self._keep_cache[0] != key:
            keep = np.full(shape, 255, dtype=np.uint8)
            for x, y, w, h in self.ignore_zones:
                cv2.rectangle(keep, (x, y), (x + w - 1, y + h - 1), 0, thickness=cv2.FILLED)
            self._keep_cache = (key, keep)
        return self._keep_cache[1]
