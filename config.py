"""Central configuration for the background-subtraction contour detector.

All tunable parameters live here so the rest of the code stays free of
magic numbers. Configs are frozen dataclasses: build a modified copy with
`dataclasses.replace(cfg, field=value)`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionConfig:
    """Parameters of the detection pipeline."""

    # Preprocessing
    blur_kernel: int = 7          # Gaussian blur kernel size (must be odd)

    # Thresholding
    diff_threshold: int = 30      # Fixed threshold on the absolute difference (0-255)
    use_otsu: bool = False        # If True, ignore diff_threshold and use Otsu's method

    # Morphology (noise removal / hole filling)
    morph_kernel: int = 5         # Structuring element size (must be odd)
    open_iterations: int = 1      # Removes small white specks
    close_iterations: int = 2     # Fills small holes inside objects

    # Contour filtering
    min_area: int = 800           # Ignore contours smaller than this (pixels)
    max_area_ratio: float = 0.9   # Ignore blobs larger than this fraction of the frame
                                  # (usually a global lighting change, not an object)

    # Shadow removal (HSV based). A shadow darkens a pixel but keeps its color.
    remove_shadows: bool = True
    shadow_value_min: float = 0.4          # Shadow if frame_V / background_V is within
    shadow_value_max: float = 0.95         # [min, max] ...
    shadow_hue_tolerance: int = 15         # ... and hue differs by at most this (OpenCV: 0-179)
    shadow_saturation_tolerance: int = 60  # ... and saturation differs by at most this (0-255)
    shadow_min_saturation: int = 30        # Below this, hue is unreliable (gray) and is ignored

    # Global brightness compensation: cancels camera auto-exposure / gain changes
    compensate_brightness: bool = True

    # Shape cleanup, as a fraction of the frame width (0 disables)
    smooth_ratio: float = 0.006   # Remove protrusions thinner than this (thin "tails")
    merge_ratio: float = 0.02     # Merge fragments closer together than this into one object

    def __post_init__(self) -> None:
        if self.blur_kernel < 1 or self.blur_kernel % 2 == 0:
            raise ValueError("blur_kernel must be a positive odd number")
        if self.morph_kernel < 1 or self.morph_kernel % 2 == 0:
            raise ValueError("morph_kernel must be a positive odd number")
        if not 0 <= self.diff_threshold <= 255:
            raise ValueError("diff_threshold must be between 0 and 255")
        if not 0.0 < self.max_area_ratio <= 1.0:
            raise ValueError("max_area_ratio must be in (0, 1]")
        if not 0.0 < self.shadow_value_min < self.shadow_value_max <= 1.0:
            raise ValueError("shadow_value_min/max must satisfy 0 < min < max <= 1")
        if not 0.0 <= self.smooth_ratio <= 0.2 or not 0.0 <= self.merge_ratio <= 0.2:
            raise ValueError("smooth_ratio and merge_ratio must be in [0, 0.2]")


@dataclass(frozen=True)
class AdaptiveConfig:
    """Parameters of the adaptive (slowly updating) background."""

    learning_rate: float = 0.01   # Weight of the new frame in the running average (0-1]
    mask_dilate: int = 9          # Grow the protected (foreground) area by this many pixels
                                  # so object edges do not bleed into the background

    def __post_init__(self) -> None:
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if self.mask_dilate < 1:
            raise ValueError("mask_dilate must be >= 1")


@dataclass(frozen=True)
class VisualConfig:
    """Parameters for drawing the results (BGR colors)."""

    contour_color: tuple = (0, 255, 0)
    bbox_color: tuple = (0, 200, 255)
    text_color: tuple = (255, 255, 255)
    line_thickness: int = 2
    mask_background_color: tuple = (0, 0, 0)   # Fill color behind the object in masking mode


@dataclass(frozen=True)
class WebcamConfig:
    """Parameters for live webcam capture."""

    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    warmup_frames: int = 10          # Frames discarded so auto-exposure can settle
    background_frames: int = 30      # Frames combined (median) into the background model;
                                     # for video input: the FIRST N frames of the file
    countdown_seconds: int = 3       # Time to leave the scene before capturing
    mirror: bool = True              # Flip horizontally so it behaves like a mirror
    window_name: str = "Contour Detector"
    output_dir: str = "results"
