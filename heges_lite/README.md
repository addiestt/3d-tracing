# Heges Lite — webcam depth surfaces and finger VFX

A Windows-oriented Python desktop experiment combining a relative-depth 3D
surface viewer with a two-hand fingertip/halftone portal effect. The source
directory is `heges_lite`; run all commands below from this directory.

`heges_launcher.py` starts one camera-owning mode at a time. `scanner_host.py`
selects `live_surface_v103.py`, falling back to `live_surface_v102.py` when
absent; `--legacy` explicitly selects the v0.8 scanner. Older scanner modules
are retained alongside the current entry points.

This is **not a calibrated metric scanner**. Depth is relative, scale is
arbitrary, and the geometry/export helpers do not create a guaranteed
watertight reconstruction. A desktop display, OpenGL-capable graphics driver,
and a webcam with Windows camera permission are needed for interactive use.

## Setup from a source checkout

Use Python 3.12 on Windows. The existing local environments use this version;
other Python/platform combinations have not been verified. The environments
and weights are intentionally not included in Git. Do not overwrite a working
local environment just to follow these clean-checkout instructions.

Create separate scanner and finger environments in PowerShell:

```powershell
py -3.12 -m venv .venv
# Install torch and torchvision here, using the CPU/CUDA command appropriate
# for your driver from https://pytorch.org/get-started/locally/ .
.\.venv\Scripts\python.exe -m pip install torch torchvision
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
py -3.12 -m venv .venv_finger
.\.venv_finger\Scripts\python.exe -m pip install -r requirements_v09.txt
```

The plain `torch torchvision` command uses the package index default; for a
specific CUDA build, replace that command with the official selector's command.
Scanner dependencies include PySide6, pyqtgraph, PyOpenGL, OpenCV, NumPy,
Pillow, Transformers and safetensors. The finger environment uses PySide6 and
MediaPipe with its numerical/OpenCV dependencies. These manifests use version
ranges, not a fully locked environment.

On first real use, the scanner's `DepthEstimator` may download
`depth-anything/Depth-Anything-V2-Small-hf` through Transformers. Finger tracking
downloads Google's `hand_landmarker.task` into `models/` if it is missing.
These interactive paths are **not offline-first**; arrange model access/cache
in advance if necessary. `--demo` avoids the camera/model inference but still
opens a GUI. No GUI or webcam execution is required for the tests below.

Launch the home window with `START_HEGES_LITE.bat` or:

```powershell
.\.venv\Scripts\python.exe heges_launcher.py
```

Choose **Finger VFX** for fullscreen tracking or **3D Scanner** for the depth
viewer. The launcher expects `.venv_finger\Scripts\python.exe` for finger mode.

### Commands and shortcuts

| What | Command |
| --- | --- |
| Launch home (normal) | `.\.venv\Scripts\python.exe heges_launcher.py` |
| Launch finger tracker directly | `.\.venv_finger\Scripts\python.exe finger_vfx.py` |
| No-webcam demo | `.\.venv_finger\Scripts\python.exe finger_vfx.py --demo` |
| Diagnostic startup | `.\.venv_finger\Scripts\python.exe finger_vfx.py --debug` |
| Synchronous MediaPipe fallback | `.\.venv_finger\Scripts\python.exe finger_vfx.py --sync` |
| Lower preprocessing resolution | `.\.venv_finger\Scripts\python.exe finger_vfx.py --tracking-width 640` |
| Choose camera 1 instead of camera 0 | `.\.venv_finger\Scripts\python.exe finger_vfx.py --camera-index 1` |

**Esc** = Home; **F9** = switch to 3D Scanner; **F8** = toggle developer diagnostics. Normal fullscreen has **no menus or configuration UI**.

## What changed under the hood?

### 1. Non-blocking capture and inference

Old v0.9.1 ran MediaPipe's `detect_for_video` on each rendered frame, which blocked rendering. v1.1 introduces a **camera capture thread** and MediaPipe Tasks **`RunningMode.LIVE_STREAM`** `detect_async` callback. Capture continuously keeps only the freshest frame. A single outstanding inference request and monotonic timestamps prevent inference backlog and stale results. The renderer draws the latest camera frame, with tracker predictions between detector results. There are no recorded frames, saved photos, network webcam streams, or extra GPU frameworks.

MediaPipe sometimes **drops intermediate frames** in async mode by design. This program deliberately does not assume every submission produces a callback. The capture/inference/render rates depend on actual CPU, webcam, and model speed.

The `--sync` fallback deliberately keeps the previous blocking `VIDEO` inference path (but still uses the improved trackers) for troubleshooting.

### 2. Better physical-hand identity

A separate `PersistentHands` tracker matches the current hand wrist/center to predicted previous positions, motion, and size, with a weak handedness-label prior. This reduces label/left-right flips from detector result order changes or short crossings. A complete overlap can still make identity ambiguous; this is a statistical best effort, not a promise of perfect tracking.

### 3. Better fingertip recognition

Uses actual MediaPipe thumb/index landmark positions with relaxed geometry tests and **hysteresis**: a fingertip already being tracked gets more generous pose thresholds. Fists won't automatically turn into portal corners. Missing or offscreen fingertips are **not invented**.

### 4. Time-aware One Euro filtering + prediction

A speed-sensitive smoothing filter handles jitter while avoiding excessive delay on fast gestures. Missing fingertips can coast along a short bounded velocity estimate for up to **145 ms**, then disappear. A single wild jump is rejected; a point that stays missing past the grace period reacquires cleanly rather than smearing back to the old position. The app still renders the **current webcam frame only**, never temporal overlays or accumulating trails.

### 5. Adaptive detection preprocessor

Near-edge hands receive more neutral image padding, remapped correctly to the original webcam coordinates. Auto preprocessing defaults to 768px wide, may try 960px with headroom near hard poses, and falls back to 640px if inference becomes expensive. This is a heuristic, **not** guaranteed to increase landmark accuracy; MediaPipe's internal model resolution is fixed.

### 6. ROI-only halftone

The portal's Bayer-style halftone runs only on its polygon bounding area, not
on the entire camera image. The threshold pattern uses absolute pixel
positions. The core tests check that regions outside the portal are preserved.

## Offline checks

The following existing synthetic tests were run on the local Windows checkout:
25 core tests and 34 tracking/pipeline tests passed. `test_geometry.py` also
passed its standalone synthetic geometry assertions. Python source syntax
was checked without importing or starting applications. These checks do not
validate physical camera tracking, OpenGL rendering or downloaded models.

To run the core tests from the project root:

```powershell
.\.venv_finger\Scripts\python.exe -m unittest discover -s tests -p "test_core.py" -v
.\.venv_finger\Scripts\python.exe -m unittest discover -s tests -p "test_*v11.py" -v
.\.venv_finger\Scripts\python.exe test_geometry.py
```

The additional scanner tests use `pytest`, which is not listed in the runtime
requirements and was absent from the local scanner environment. They were not
run during repository preparation. If installed separately, run the actual
files present in this checkout:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_geometry.py tests\test_true_sculpt_v102.py
```

One existing assertion in `test_true_sculpt_v102.py` expects a v1.0.2-only
scanner loader, whereas `scanner_host.py` now prefers v1.0.3. That assertion
is stale; source and tests have deliberately not been changed by the
documentation/upload preparation.

## What stays local

`.venv/`, `.venv_finger/`, models, caches, bytecode, logs, temporary files and
generated PLY/OBJ exports and the existing saved `surface.png`/`hand.png` views
are excluded from Git. The outer distribution ZIP
is also excluded by the repository-root ignore file. Recreate dependencies
from the manifests and acquire model weights separately; no local environment,
weights or exported scans should be bundled in a source upload.

## F8 troubleshooting values

F8 shows detected hand count, accepted/rejected finger candidates, held fingertips, approximate tracking age, inference time, display FPS, rejection count and portal state. If `hands=0` at the edge, MediaPipe lost the hand; if `hands=2` but tips are missing, pose-gating or visibility may be involved. A rising inference time means the device is bottlenecked.

**Near lens:** Webcams cannot focus arbitrarily close, and extremely large hands may be cropped. Increase physical distance, improve lighting, or try a wider-angle webcam. **At border:** padding may help only when actual landmarks are still visible. No algorithm can reliably know an invisible fingertip's true physical position.

**No portal:** Hold both hands in view, with four visible thumb/index fingertips. The four points must form a reasonably large convex quadrilateral; crossing lines that collapse or self-overlap are deliberately rejected to prevent wild flashing polygons.

**Smoothness feels worse:** Try `--tracking-width 640`, `--max-fps 30`, or `--sync`. Use F8 to compare instead of guessing. The adaptive filter settings live in `finger_tracking_v11.py` under `TrackerSettings`, but manual tweaking is not necessary for normal use.

**Webcam error or black screen:** Close scanner/other webcam apps, verify Windows camera permissions, then retry. If on a different webcam, use `--camera-index 1`.

**Async mode crashes:** Run the included `START_FINGER_V11_SYNC.bat`, or launch with `--sync` as above. This does not require reinstalling or downgrading MediaPipe.

## Files

- `finger_vfx.py`: fullscreen GUI, camera thread, async/sync detector, diagnostics, lifecycle and key controls.
- `finger_tracking_v11.py`: standalone motion/identity/pose/prediction engine (NumPy).
- `finger_core.py`: existing detection-space geometry helpers and the ROI-optimized halftone renderer.
- `heges_launcher.py`: home window and scanner/finger child-process switching.
- `tests/test_tracking_v11.py`: pure synthetic tracking tests.
- `tests/test_pipeline_v11.py`: simulated asynchronous callback and no-backlog tests, with stubbed UI.
- `tests/test_core.py`: legacy feature tests.
- `START_FINGER_V11_SYNC.bat`: compatibility fallback.
- `START_FINGER_V11_DEBUG.bat`: optional diagnostics start.

**Architecture reference:** [Google AI Edge Hand Landmarker (Python)](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python). The official API documents `VIDEO`, `LIVE_STREAM`, `result_callback`, `detect_async`, and the possibility of dropped frames in async mode.
