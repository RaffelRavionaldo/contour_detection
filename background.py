"""Background model: the reference image that the current frame is compared to."""

from __future__ import annotations

from typing import Callable, List, Optional

import cv2
import numpy as np

from preprocessing import preprocess
from utils import load_image, read_frame

# Callback signature: (current_frame, frames_captured_so_far, total_frames)
FrameCallback = Callable[[np.ndarray, int, int], None]


class BackgroundModel:
    """Holds the reference background and its preprocessed (blurred) version."""

    def __init__(self, image: np.ndarray, blur_kernel: int) -> None:
        self.blur_kernel = blur_kernel
        self.image = image
        self.blurred = preprocess(image, blur_kernel)
        self._accumulator: Optional[np.ndarray] = None   # float copy, created on first update

    @property
    def shape(self) -> tuple:
        """(height, width) of the background."""
        return self.image.shape[:2]

    def update(
        self,
        frame: np.ndarray,
        foreground_mask: np.ndarray,
        learning_rate: float,
        dilate_size: int = 9,
    ) -> None:
        """Slowly blend `frame` into the background (running average).

        Only pixels OUTSIDE `foreground_mask` are updated. Gradual lighting
        changes are therefore absorbed, while objects currently in the scene are
        protected from being averaged into the background. The protected area is
        dilated first so soft object edges do not leak in.

        Trade-off: pixels that stay "foreground" are never updated, so an object
        that is moved permanently keeps being reported until the background is
        recaptured.
        """
        if frame.shape[:2] != self.shape:
            raise ValueError(f"Frame size {frame.shape[:2]} does not match background size {self.shape}")

        if self._accumulator is None:
            self._accumulator = self.image.astype(np.float32)

        protected = foreground_mask
        if dilate_size > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
            protected = cv2.dilate(foreground_mask, kernel)

        cv2.accumulateWeighted(frame, self._accumulator, learning_rate, mask=cv2.bitwise_not(protected))
        self.image = cv2.convertScaleAbs(self._accumulator)
        self.blurred = preprocess(self.image, self.blur_kernel)

    @classmethod
    def from_file(cls, path: str, blur_kernel: int) -> "BackgroundModel":
        """Build the model from a single background image on disk."""
        return cls(load_image(path), blur_kernel)

    @classmethod
    def from_frames(cls, frames: List[np.ndarray], blur_kernel: int) -> "BackgroundModel":
        """Build the model from several frames using the per-pixel median.

        The median is robust to brief disturbances (e.g. someone walking
        through the scene while the background is being captured) and
        averages out sensor noise.
        """
        if not frames:
            raise ValueError("At least one frame is required to build a background")
        median = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
        return cls(median, blur_kernel)

    @classmethod
    def from_camera(
        cls,
        capture: cv2.VideoCapture,
        num_frames: int,
        blur_kernel: int,
        mirror: bool = False,
        on_frame: Optional[FrameCallback] = None,
    ) -> "BackgroundModel":
        """Capture `num_frames` from the camera and build the model from them."""
        frames: List[np.ndarray] = []
        for index in range(num_frames):
            frame = read_frame(capture, mirror)
            frames.append(frame)
            if on_frame is not None:
                on_frame(frame, index + 1, num_frames)
        return cls.from_frames(frames, blur_kernel)
