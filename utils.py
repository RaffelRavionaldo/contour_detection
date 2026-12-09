"""Small helpers shared across modules: image I/O, drawing, FPS counting."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_image(path: str) -> np.ndarray:
    """Load an image from disk as a BGR array, raising clear errors on failure."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    image = cv2.imread(str(file_path))
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def save_image(image: np.ndarray, path: Path) -> Path:
    """Save an image, creating parent directories if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Could not write image: {path}")
    return path


def timestamped_path(directory: str, prefix: str, extension: str = ".png") -> Path:
    """Build a unique output path such as results/masking_20261118_153045.png."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return Path(directory) / f"{prefix}_{stamp}{extension}"


def resize_to_match(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Resize `image` to the height/width of `reference` (no-op if already equal)."""
    height, width = reference.shape[:2]
    if image.shape[:2] == (height, width):
        return image
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def read_frame(capture: cv2.VideoCapture, mirror: bool = False) -> np.ndarray:
    """Read one frame from a capture device, optionally mirrored."""
    ok, frame = capture.read()
    if not ok or frame is None:
        raise RuntimeError("Failed to read a frame from the camera")
    return cv2.flip(frame, 1) if mirror else frame


def draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple,
    scale: float = 0.6,
    color: tuple = (255, 255, 255),
    thickness: int = 1,
) -> None:
    """Draw anti-aliased text with a dark outline so it stays readable on any background."""
    # The outline uses the SAME thickness as the text, shifted in 4 directions.
    # (A thicker stroke changes glyph advance widths and misaligns the outline.)
    x, y = origin
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(image, text, (x + dx, y + dy), FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(image, text, origin, FONT, scale, color, thickness, cv2.LINE_AA)


class FPSCounter:
    """Exponentially smoothed frames-per-second estimate."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self._smoothing = smoothing
        self._last: Optional[float] = None
        self.fps: float = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last is not None:
            instant = 1.0 / max(now - self._last, 1e-6)
            self.fps = instant if self.fps == 0.0 else (
                self._smoothing * self.fps + (1 - self._smoothing) * instant
            )
        self._last = now
        return self.fps
