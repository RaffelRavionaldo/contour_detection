# Background Subtraction Contour Detector

Detects objects by comparing a **background reference** with the **current image, video frame or webcam frame**,
then outputs either detections (contours + bounding boxes) or a masked foreground.
Built from scratch with OpenCV and NumPy: shadow removal, brightness compensation, adaptive background,
live tuning sliders and a debug view.

![shadow removal comparison](sample/shadow_removal_comparison.png)

## Features

- **Three input sources**: static images, video files (optionally saved as a result video) or a live webcam
- **Two output modes**: detection (contours, bounding boxes, area labels) and masking (foreground only)
- **Flexible background**: a file on disk, the median of the first N frames of a video, or a live webcam capture
- **Shadow removal** in HSV space
- **Brightness compensation** that cancels camera auto-exposure changes
- **Shape cleanup**: removes thin protrusions and merges fragments of the same object
- **Adaptive background** that absorbs gradual lighting changes
- **Ignore zones** for regions that keep changing (monitors, blinking lights)
- **Live sliders and a debug view** to tune parameters by looking at the intermediate masks
- **Clean, modular code**: one responsibility per file, all parameters in a single config

! [example result](sample/result.gif)

## How it works

```
background ─┐
            ├─ blur ─► brightness ─► absdiff ─► threshold ─► morphology ─► shadow ─► shape ─► contours ─► area
current   ──┘          compensation                                         removal   cleanup            filter
                                                                                                           │
                                                                          ┌────────────────────────────────┴───┐
                                                                   detection mode                        masking mode
                                                            (contours, boxes, labels)            (foreground only, rest filled)
```

1. **Background model** – a single image, or the per-pixel median of ~30 frames (the first N frames of a
   video, or a live webcam capture), which is robust to noise.
2. **Preprocessing** – Gaussian blur, applied identically to background and frame. Color is kept so objects
   with a luminance similar to the background are still detected.
3. **Brightness compensation** (`exposure.py`) – cameras with auto-exposure change their gain when something
   enters the scene, which looks like a huge change on bright surfaces. A robust linear fit
   `background ≈ gain · frame + offset` is estimated from the pixels that did not change and applied to the frame.
4. **Difference** – `cv2.absdiff` per channel (largest channel difference wins), then a fixed or Otsu threshold.
5. **Morphology** – opening removes specks, closing fills holes.
6. **Shadow removal** (`shadow.py`) – in HSV, a pixel that is darker than the background but keeps almost the same
   hue and saturation is treated as shadow and removed from the mask.
7. **Shape cleanup** – opening removes thin "tails", a wider closing merges fragments of one object. Sizes are
   relative to the frame width, and wide frames are processed at reduced size for speed.
8. **Contours** – external contours, filtered by minimum area (noise) and maximum area (global lighting changes).

### Adaptive background (webcam and video)

With `--adaptive` (or the `a` key) the background is updated with a running average,
`bg = (1 - α)·bg + α·frame`, **only on pixels that did not change** (the changed area is dilated first).
Gradual lighting changes are absorbed, while objects currently in the scene are protected from being
averaged into the background. Default learning rate α = 0.01.

## Project structure

| File | Responsibility |
|------|----------------|
| `main.py` | CLI, image / video / webcam sources, shared real-time loop, sliders |
| `config.py` | All tunable parameters (dataclasses) |
| `background.py` | Background model (from file, frames or camera) + adaptive update |
| `preprocessing.py` | Gaussian blur |
| `exposure.py` | Global brightness compensation |
| `detector.py` | The detection pipeline, ignore zones, shape cleanup |
| `shadow.py` | HSV shadow classification |
| `visualizer.py` | The two output modes and the debug view |
| `utils.py` | Image I/O, drawing, FPS counter |

## Install

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Static images
python main.py --source image --background bg.jpg --input current.jpg --mode detection
python main.py --source image --background bg.jpg --input current.jpg --mode both --no-display

# Video file: background = median of the first N frames (N = background_frames in config.py)
python main.py --source video --input clip.mp4 --output result.mp4
python main.py --source video --input clip.mp4 --background bg.jpg --no-display --output result.mp4

# Webcam, background captured live (countdown, then median of 30 frames)
python main.py --source webcam --mode masking

# Webcam compared directly against a background image from disk (no capture step)
python main.py --source webcam --background bg.jpg --mode detection

# Adaptive background, and an ignore zone over a monitor at x=700, y=60, 140x100 px
python main.py --source webcam --adaptive --learning-rate 0.02
python main.py --source video --input clip.mp4 --ignore 700,60,140,100
```

Keys (webcam and video):

| Key | Action |
|-----|--------|
| `m` | switch mode (detection / masking) |
| `b` | recapture the background from the camera (webcam only) |
| `a` | toggle adaptive background |
| `r` | toggle shadow removal |
| `c` | toggle brightness compensation |
| `d` | toggle the debug view |
| `Space` | pause / resume (video only) |
| `s` | save snapshot |
| `q` / `Esc` | quit |

**Sliders** in the window: `Threshold`, `Min area`, `Merge px`, `Shadows` (0/1), `Brightness` (0/1).
While **paused**, moving a slider re-processes the paused frame, so you can tune on a single frame.

**Debug view** (`d`): a 2x2 panel with the raw difference (heat map), all changed pixels, the pixels classified as
shadow, and the final mask. It shows *why* something was or was not detected.

For video, the result is written without the on-screen text so it can be used as a clean demo,
`--no-display` runs headless. When `--background` is given with the webcam, each frame is resized to the
background's size and mirroring is turned off automatically (use `--mirror` to force it).

Other flags: `--threshold`, `--otsu`, `--min-area`, `--blur`, `--no-shadow-removal`, `--no-brightness-comp`.

## Configuration

All defaults live in `config.py`.

| Parameter | Default | Effect |
|-----------|---------|--------|
| `blur_kernel` | 7 | Gaussian blur size (odd). Larger = less noise, less detail |
| `diff_threshold` | 30 | Minimum per-pixel change (0-255) to count as foreground |
| `use_otsu` | False | Pick the threshold automatically instead |
| `morph_kernel` / `open_iterations` / `close_iterations` | 5 / 1 / 2 | Noise removal and hole filling |
| `min_area` | 800 | Smallest contour (px) kept as an object. Raise it for HD video |
| `max_area_ratio` | 0.9 | Blobs covering more of the frame than this are ignored |
| `compensate_brightness` | True | Cancel global brightness / auto-exposure changes |
| `smooth_ratio` | 0.006 | Remove protrusions thinner than this fraction of the frame width |
| `merge_ratio` | 0.02 | Merge fragments closer than this fraction of the frame width |
| `shadow_value_min` / `shadow_value_max` | 0.4 / 0.95 | Brightness ratio range that counts as shadow |
| `shadow_hue_tolerance` / `shadow_saturation_tolerance` | 15 / 60 | How much hue/saturation may differ for a shadow |
| `learning_rate` (adaptive) | 0.01 | How fast the background follows the scene |
| `background_frames` | 30 | Frames combined into the background: live capture (webcam) or the first N frames (video) |

## Tuning guide

Open the debug view (`d`) and pause (`Space`), then match what you see:

| Symptom | Likely cause | Try |
|---------|--------------|-----|
| Huge blob on a bright surface when something enters | Camera auto-exposure | Make sure `Brightness` is on, raise `Threshold` |
| Person is cut into pieces | Low contrast, or shadow removal eating dark clothes | Raise `Merge px`, turn `Shadows` off, lower `Threshold` |
| Object missing entirely | Contrast below the threshold | Lower `Threshold` and check the "Difference" panel |
| Thin lines along edges of static objects | Camera moved slightly | Use a tripod, this method cannot fix it (see limitations) |
| A monitor / light keeps triggering | Content that changes by itself | Add `--ignore X,Y,W,H` |
| Lots of tiny detections | Noise | Raise `Min area` or `Threshold` |

## Test videos

- **OpenCV `vtest.avi`** (static camera, pedestrians, 768x576, 795 frames, 10 fps): used in OpenCV's own
  background-subtraction tutorials. <https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi>

  for background, see at the sample/background_samples_data_vtest

## Failure cases and limitations

- Needs a **static camera**. Even a sub-pixel camera shake makes every sharp edge look like a change.

! [Result on static camera](sample/result_2.gif)

- Surveillance cameras with strong auto-exposure and mostly dark scenes are hard: dark clothing on a dark
  background has almost no contrast. Brightness compensation helps with the exposure shifts but not with low contrast.
- Without `--background`, video input assumes the **first N frames show the empty scene**, an object that is
  already there (and stays) becomes part of the background. Pass `--background` in that case.
- Shadow removal cannot tell a **dark gray/black object on a gray background** (or any monochrome video) from a shadow,
  and may remove it. Turn it off with `r` for black-and-white footage.

! [Result on Dark condition](sample/result_3.gif)

- Merging nearby fragments can also join two objects that are close together.
- With the adaptive background, an object that is moved **permanently** keeps being reported until the
  background is recaptured, because pixels flagged as foreground are never updated.
- Sliders are available for webcam and video, image mode uses the config and CLI flags.

## Possible Use case

- Security camera for detecting person enter restricted area.
- Auto labelling for training object detection and segmentation models.
- etc.