"""Entry point: background-subtraction contour detection on images, video files or a webcam.

Examples
--------
Static images (saves the result, shows a window):
    python main.py --source image --background bg.jpg --input current.jpg --mode detection

Video file (background = median of the first N frames, N = background_frames in config.py):
    python main.py --source video --input clip.mp4 --output result.mp4
    python main.py --source video --input clip.mp4 --background bg.jpg --no-display --output result.mp4

Live webcam:
    python main.py --source webcam --mode masking
    python main.py --source webcam --background bg.jpg --adaptive

Ignore a region that keeps changing (e.g. a monitor): --ignore X,Y,W,H  (repeatable)

Keys (webcam / video): [m] switch mode          [b] recapture background (webcam only)
                       [a] toggle adaptive bg   [r] toggle shadow removal
                       [c] toggle brightness compensation
                       [d] toggle debug view    [Space] pause (video)
                       [s] save snapshot        [q]/[Esc] quit
Sliders in the window: Threshold, Min area, Merge px, Shadows, Brightness.
When paused, moving a slider re-processes the paused frame so you can tune on a single frame.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from background import BackgroundModel
from config import AdaptiveConfig, DetectionConfig, VisualConfig, WebcamConfig
from detector import ContourDetector, Zone
from utils import (
    FPSCounter,
    draw_text,
    load_image,
    read_frame,
    resize_to_match,
    save_image,
    timestamped_path,
)
from visualizer import Mode, render, render_debug

DEBUG_WINDOW = "Debug view"
MAX_MIN_AREA = 20000      # Upper end of the "Min area" slider (pixels)


def on_off(value: bool) -> str:
    return "on" if value else "off"


# --------------------------------------------------------------------- CLI

def parse_zone(text: str) -> Zone:
    """Parse 'x,y,w,h' into a rectangle."""
    try:
        x, y, w, h = (int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected four integers: X,Y,W,H")
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("X and Y must be >= 0, W and H must be > 0")
    return (x, y, w, h)


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect objects by comparing the current image with a background image."
    )
    parser.add_argument("--source", choices=["image", "video", "webcam"], required=True,
                        help="Input source")
    parser.add_argument("--mode", choices=["detection", "masking", "both"], default="detection",
                        help="Output mode ('both' is only available for --source image)")
    parser.add_argument("--background",
                        help="Path to the background image. Required for --source image; optional "
                             "for video (default: median of the first N frames) and webcam "
                             "(default: captured live from the camera)")
    parser.add_argument("--input", help="Path to the current image (image) or the video file (video)")
    parser.add_argument("--output",
                        help="Output file: an image for --source image (default: "
                             "results/<mode>_<timestamp>.png) or a video for --source video "
                             "(default: not saved)")
    parser.add_argument("--no-display", action="store_true",
                        help="Do not open a preview window (image and video sources)")
    parser.add_argument("--ignore", type=parse_zone, action="append", metavar="X,Y,W,H",
                        help="Rectangle (in background/frame pixels) whose changes are ignored; repeatable")

    webcam_group = parser.add_argument_group("webcam source")
    webcam_group.add_argument("--camera", type=int, default=None, help="Camera index (default: 0)")
    webcam_group.add_argument("--mirror", action="store_true",
                              help="Force horizontal mirroring (default: on, except when --background is given)")
    webcam_group.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirroring")

    adaptive_group = parser.add_argument_group("adaptive background (webcam and video)")
    adaptive_group.add_argument("--adaptive", action="store_true",
                                help="Start with the adaptive background enabled (toggle with 'a')")
    adaptive_group.add_argument("--learning-rate", type=float, default=None,
                                help="Adaptive background learning rate in (0, 1] (default: 0.01)")

    tuning = parser.add_argument_group("tuning")
    tuning.add_argument("--threshold", type=int, default=None, help="Difference threshold (0-255)")
    tuning.add_argument("--otsu", action="store_true", help="Use Otsu's automatic threshold")
    tuning.add_argument("--min-area", type=int, default=None, help="Minimum contour area in pixels")
    tuning.add_argument("--blur", type=int, default=None, help="Gaussian blur kernel size (odd)")
    tuning.add_argument("--no-shadow-removal", action="store_true",
                        help="Disable shadow removal (toggle live with 'r')")
    tuning.add_argument("--no-brightness-comp", action="store_true",
                        help="Disable global brightness compensation (toggle live with 'c')")

    args = parser.parse_args(argv)

    if args.source == "image" and not (args.background and args.input):
        parser.error("--source image requires --background and --input")
    if args.source == "image" and args.adaptive:
        parser.error("--adaptive is only available for --source webcam and --source video")
    if args.source == "video" and not args.input:
        parser.error("--source video requires --input")
    if args.source == "video" and args.no_display and not args.output:
        parser.error("--no-display with --source video needs --output, otherwise nothing is produced")
    if args.source in ("webcam", "video") and args.mode == "both":
        parser.error("--mode both is only available for --source image")
    if args.mirror and args.no_mirror:
        parser.error("--mirror and --no-mirror cannot be used together")
    return args


def build_detection_config(args: argparse.Namespace) -> DetectionConfig:
    """Apply CLI overrides on top of the default detection config."""
    overrides = {}
    if args.threshold is not None:
        overrides["diff_threshold"] = args.threshold
    if args.otsu:
        overrides["use_otsu"] = True
    if args.min_area is not None:
        overrides["min_area"] = args.min_area
    if args.blur is not None:
        overrides["blur_kernel"] = args.blur
    if args.no_shadow_removal:
        overrides["remove_shadows"] = False
    if args.no_brightness_comp:
        overrides["compensate_brightness"] = False
    return replace(DetectionConfig(), **overrides)


def make_detector(det_cfg: DetectionConfig, args: argparse.Namespace) -> ContourDetector:
    detector = ContourDetector(det_cfg)
    detector.ignore_zones = list(args.ignore or [])
    return detector


# ------------------------------------------------------------ live controls

def create_controls(window: str, detector: ContourDetector, width: int) -> None:
    """Add the sliders to the window."""
    cfg = detector.config
    noop = lambda _value: None
    cv2.createTrackbar("Threshold", window, min(cfg.diff_threshold, 255), 255, noop)
    cv2.createTrackbar("Min area", window, min(cfg.min_area, MAX_MIN_AREA), MAX_MIN_AREA, noop)
    cv2.createTrackbar("Merge px", window, min(round(cfg.merge_ratio * width), 100), 100, noop)
    cv2.createTrackbar("Shadows", window, int(detector.remove_shadows), 1, noop)
    cv2.createTrackbar("Brightness", window, int(detector.compensate_brightness), 1, noop)


def read_controls(window: str, detector: ContourDetector, width: int) -> bool:
    """Apply the slider positions to the detector. Returns True if anything changed."""
    names = ("Threshold", "Min area", "Merge px", "Shadows", "Brightness")
    values = {name: cv2.getTrackbarPos(name, window) for name in names}
    if any(value < 0 for value in values.values()):      # window or sliders not ready yet
        return False

    cfg = detector.config
    changes = {}
    if values["Threshold"] != cfg.diff_threshold:
        changes["diff_threshold"] = values["Threshold"]
    if values["Min area"] != min(cfg.min_area, MAX_MIN_AREA):
        changes["min_area"] = values["Min area"]
    if values["Merge px"] != min(round(cfg.merge_ratio * width), 100):
        changes["merge_ratio"] = values["Merge px"] / width
    changed = bool(changes)
    if changes:
        detector.update_config(**changes)

    shadows, brightness = bool(values["Shadows"]), bool(values["Brightness"])
    if shadows != detector.remove_shadows:
        detector.remove_shadows, changed = shadows, True
    if brightness != detector.compensate_brightness:
        detector.compensate_brightness, changed = brightness, True
    return changed


def draw_hud(image: np.ndarray, top: list, bottom: list) -> None:
    """Draw status lines at the top and key hints at the bottom, scaled to the frame width."""
    scale = min(max(image.shape[1] / 1100.0, 0.5), 1.2)
    line = int(30 * scale)
    for i, text in enumerate(top):
        draw_text(image, text, (10, line * (i + 1)), scale=0.6 * scale)
    for i, text in enumerate(reversed(bottom)):
        draw_text(image, text, (10, image.shape[0] - 10 - int(line * 0.8) * i), scale=0.5 * scale)


def draw_zones(image: np.ndarray, zones: list) -> None:
    """Outline the ignore zones (display only)."""
    for x, y, w, h in zones:
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), (160, 160, 160), 1)
        draw_text(image, "ignored", (x + 4, y + 16), scale=0.45, color=(200, 200, 200))


# ------------------------------------------------------------- image source

def run_image(args: argparse.Namespace, det_cfg: DetectionConfig, vis_cfg: VisualConfig,
              cam_cfg: WebcamConfig) -> None:
    background = BackgroundModel.from_file(args.background, det_cfg.blur_kernel)
    frame = resize_to_match(load_image(args.input), background.image)

    detector = make_detector(det_cfg, args)
    result = detector.detect(background, frame)
    print(f"Detected {len(result.detections)} object(s)")

    if args.mode == "both":
        output = np.hstack([
            render(frame, result, Mode.DETECTION, vis_cfg),
            render(frame, result, Mode.MASKING, vis_cfg),
        ])
    else:
        output = render(frame, result, Mode(args.mode), vis_cfg)

    path = args.output or timestamped_path(cam_cfg.output_dir, args.mode)
    print(f"Saved: {save_image(output, path)}")

    if not args.no_display:
        cv2.imshow("Contour Detector", output)
        print("Press any key in the window to close it.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ------------------------------------------- shared loop (webcam and video)

def run_stream(
    next_frame: Callable[[], Optional[np.ndarray]],
    background: BackgroundModel,
    background_label: str,
    detector: ContourDetector,
    args: argparse.Namespace,
    vis_cfg: VisualConfig,
    cam_cfg: WebcamConfig,
    adaptive_cfg: AdaptiveConfig,
    *,
    display: bool = True,
    writer: Optional[cv2.VideoWriter] = None,
    recapture: Optional[Callable[[], BackgroundModel]] = None,
    pausable: bool = False,
    total_frames: Optional[int] = None,
) -> Tuple[int, int]:
    """Process frames until the stream ends or the user quits.

    `next_frame` returns the next BGR frame, or None when the stream is over.
    Returns (frames_processed, frames_with_detections).
    """
    mode = Mode(args.mode)
    adaptive_on = args.adaptive
    fps_counter = FPSCounter()
    window = cam_cfg.window_name
    paused = show_debug = refresh = False

    frame = result = rendered = None
    processed = with_detections = 0
    fps = 0.0

    if display:
        create_controls(window, detector, background.shape[1])

    while True:
        controls_changed = read_controls(window, detector, background.shape[1]) if display else False

        if not paused:
            refresh = False
            frame = next_frame()
            if frame is None:
                break
            # A background loaded from disk may differ in size from the incoming frame;
            # the background is the reference, so the frame is resized to match it.
            frame = resize_to_match(frame, background.image)
            result = detector.detect(background, frame)

            if adaptive_on:
                background.update(frame, result.change_mask,
                                  adaptive_cfg.learning_rate, adaptive_cfg.mask_dilate)

            rendered = render(frame, result, mode, vis_cfg)
            if writer is not None:
                writer.write(rendered)

            processed += 1
            with_detections += bool(result.detections)
            fps = fps_counter.tick()
            if not display and processed % 30 == 0:
                suffix = f"/{total_frames}" if total_frames else ""
                print(f"  processed {processed}{suffix} frames", flush=True)
        elif controls_changed or refresh:
            # Paused: re-process the same frame so slider/toggle changes are visible immediately.
            result = detector.detect(background, frame)
            rendered = render(frame, result, mode, vis_cfg)
            refresh = False

        if not display:
            continue

        shown = rendered.copy()
        draw_zones(shown, detector.ignore_zones)
        frame_text = f"   Frame: {processed}" + (f"/{total_frames}" if total_frames else "")
        bright = (f"on (x{result.brightness_gain:.2f} {result.brightness_offset:+.0f})"
                  if detector.compensate_brightness else "off")
        draw_hud(
            shown,
            top=[f"Mode: {mode.value}   Objects: {len(result.detections)}   FPS: {fps:.0f}"
                 f"{frame_text}" + ("   [PAUSED]" if paused else ""),
                 f"BG: {background_label}   Adaptive: {on_off(adaptive_on)}   "
                 f"Shadows: {on_off(detector.remove_shadows)}   Brightness: {bright}"],
            bottom=[("[space] pause  " if pausable else "") + ("[b] bg  " if recapture else "")
                    + "[m] mode  [a] adaptive",
                    "[r] shadows  [c] brightness  [d] debug  [s] save  [q] quit"],
        )
        cv2.imshow(window, shown)
        if show_debug:
            cv2.imshow(DEBUG_WINDOW, render_debug(frame, result))

        key = cv2.waitKey(30 if paused else 1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            mode = mode.toggle()
            rendered = render(frame, result, mode, vis_cfg)     # also refreshes a paused frame
        elif key == ord("a"):
            adaptive_on = not adaptive_on
        elif key == ord("r"):
            detector.remove_shadows = not detector.remove_shadows
            cv2.setTrackbarPos("Shadows", window, int(detector.remove_shadows))
            refresh = True
        elif key == ord("c"):
            detector.compensate_brightness = not detector.compensate_brightness
            cv2.setTrackbarPos("Brightness", window, int(detector.compensate_brightness))
            refresh = True
        elif key == ord("d"):
            show_debug = not show_debug
            if not show_debug:
                cv2.destroyWindow(DEBUG_WINDOW)
        elif key == ord(" ") and pausable:
            paused = not paused
        elif key == ord("b") and recapture is not None:
            background = recapture()
            background_label = "live"
        elif key == ord("s"):
            path = save_image(rendered, timestamped_path(cam_cfg.output_dir, mode.value))
            print(f"Saved: {path}")

    return processed, with_detections


# ------------------------------------------------------------ webcam source

def capture_background(capture: cv2.VideoCapture, cam_cfg: WebcamConfig,
                       det_cfg: DetectionConfig) -> BackgroundModel:
    """Show a countdown (so the user can leave the scene), then capture the background."""
    deadline = time.time() + cam_cfg.countdown_seconds
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        frame = read_frame(capture, cam_cfg.mirror)
        draw_text(frame, "Clear the scene - capturing background in", (20, 40), scale=0.7)
        draw_text(frame, f"{int(remaining) + 1}", (20, 90), scale=1.8, thickness=3)
        cv2.imshow(cam_cfg.window_name, frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            raise KeyboardInterrupt

    def show_progress(frame: np.ndarray, done: int, total: int) -> None:
        preview = frame.copy()
        draw_text(preview, f"Capturing background... {done}/{total}", (20, 40), scale=0.7)
        cv2.imshow(cam_cfg.window_name, preview)
        cv2.waitKey(1)

    return BackgroundModel.from_camera(
        capture, cam_cfg.background_frames, det_cfg.blur_kernel,
        mirror=cam_cfg.mirror, on_frame=show_progress,
    )


def run_webcam(args: argparse.Namespace, det_cfg: DetectionConfig, vis_cfg: VisualConfig,
               cam_cfg: WebcamConfig, adaptive_cfg: AdaptiveConfig) -> None:
    # Load the background file BEFORE opening the camera so a bad path fails fast.
    file_background: Optional[BackgroundModel] = None
    if args.background:
        file_background = BackgroundModel.from_file(args.background, det_cfg.blur_kernel)
        print(f"Using background image: {args.background} "
              f"({file_background.shape[1]}x{file_background.shape[0]})")

    capture = cv2.VideoCapture(cam_cfg.camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open camera {cam_cfg.camera_index}")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.frame_width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.frame_height)
    cv2.namedWindow(cam_cfg.window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    try:
        for _ in range(cam_cfg.warmup_frames):   # let auto-exposure settle
            read_frame(capture)
        if file_background is not None:
            background, label = file_background, "file"
        else:
            background, label = capture_background(capture, cam_cfg, det_cfg), "live"

        run_stream(
            lambda: read_frame(capture, cam_cfg.mirror),
            background, label, make_detector(det_cfg, args), args, vis_cfg, cam_cfg, adaptive_cfg,
            recapture=lambda: capture_background(capture, cam_cfg, det_cfg),
        )
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        cv2.destroyAllWindows()


# ------------------------------------------------------------- video source

def run_video(args: argparse.Namespace, det_cfg: DetectionConfig, vis_cfg: VisualConfig,
              cam_cfg: WebcamConfig, adaptive_cfg: AdaptiveConfig) -> None:
    # Fail fast on bad paths, before doing any work.
    if not Path(args.input).is_file():
        raise FileNotFoundError(f"Video not found: {args.input}")
    file_background: Optional[BackgroundModel] = None
    if args.background:
        file_background = BackgroundModel.from_file(args.background, det_cfg.blur_kernel)
        print(f"Using background image: {args.background} "
              f"({file_background.shape[1]}x{file_background.shape[0]})")

    capture = cv2.VideoCapture(args.input)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {args.input}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or None

    display = not args.no_display
    if display:
        cv2.namedWindow(cam_cfg.window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    writer: Optional[cv2.VideoWriter] = None
    try:
        if file_background is not None:
            background, label = file_background, "file"
        else:
            # Background = per-pixel median of the first N frames (assumes the scene starts empty).
            wanted = cam_cfg.background_frames
            frames = []
            for _ in range(wanted):
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
            if not frames:
                raise RuntimeError("The video has no readable frames")
            if len(frames) < wanted:
                print(f"Warning: the video has only {len(frames)} frames; "
                      f"background built from those instead of {wanted}.")
            background = BackgroundModel.from_frames(frames, det_cfg.blur_kernel)
            label = f"first {len(frames)} frames"
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)   # process the whole video, from the start
            print(f"Background: median of the first {len(frames)} frames")

        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            height, width = background.shape
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Cannot create output video: {out_path}")

        def next_frame() -> Optional[np.ndarray]:
            ok, frame = capture.read()
            return frame if ok else None

        processed, with_detections = run_stream(
            next_frame, background, label, make_detector(det_cfg, args), args, vis_cfg, cam_cfg,
            adaptive_cfg, display=display, writer=writer, pausable=True, total_frames=total_frames,
        )
        print(f"Processed {processed} frame(s); objects detected in {with_detections} of them")
        if args.output:
            print(f"Saved: {args.output}")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()


# --------------------------------------------------------------------- main

def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)

    try:
        det_cfg = build_detection_config(args)
        vis_cfg = VisualConfig()
        cam_cfg = WebcamConfig()
        adaptive_cfg = AdaptiveConfig()

        if args.camera is not None:
            cam_cfg = replace(cam_cfg, camera_index=args.camera)
        if args.learning_rate is not None:
            adaptive_cfg = replace(adaptive_cfg, learning_rate=args.learning_rate)

        if args.source == "webcam":
            if args.no_mirror:
                mirror = False
            elif args.mirror:
                mirror = True
            elif args.background:
                # A background file is not mirrored, so the live frames must not be either,
                # otherwise object positions would not line up with the reference.
                mirror = False
                print("Note: mirroring disabled because --background was given "
                      "(use --mirror to force it).")
            else:
                mirror = cam_cfg.mirror
            cam_cfg = replace(cam_cfg, mirror=mirror)

        if args.source == "image":
            run_image(args, det_cfg, vis_cfg, cam_cfg)
        elif args.source == "video":
            run_video(args, det_cfg, vis_cfg, cam_cfg, adaptive_cfg)
        else:
            run_webcam(args, det_cfg, vis_cfg, cam_cfg, adaptive_cfg)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
