# Heges Lite v1.1 — Tracking Engine Changelog

## New
- Separate `finger_tracking_v11.py` engine for identity, pose hysteresis, adaptive smoothing, bounded prediction and diagnostics.
- Latest-frame webcam capture thread independent of GUI and inference.
- MediaPipe HandLandmarker LIVE_STREAM asynchronous inference with a single outstanding callback. Stale queued webcam frames are discarded.
- Synchronous VIDEO fallback with `--sync` and a Windows `.bat` launcher.
- Optional diagnostics show inference latency, tracking sample age, display FPS, outliers, rejected poses and hand count.
- Adaptive detector preprocessing margin/width with conservative load-dependent policy.

## Improved
- Short disappearance prediction (up to 145 milliseconds) instead of a static point hold.
- Motion-based persistent two-hand labels across detector result-order flips and short crossings.
- Fingertip straightness checks with hysteresis to reduce unnecessary rejection.
- ROI-optimized halftone maintains exact Bayer-pattern phase and the same rendered pixels as v1.0.

## Protected
- No changes to live_surface_v10.py, heges_mesh_engine.py, scanner_host.py, White Points or scanner dependencies.
- No webcam recording or photo export in Finger VFX.
- Existing full-screen UI, Esc/F8/F9 keyboard navigation and portal effect maintained.

## Caveats
- Inference and capture rates depend on the camera, CPU and drivers.
- Fully occluded/out-of-frame hands and autofocus failures are not recoverable with software alone.
- Windows desktop live tests still needed; 77 CPU/offline tests passed in this release.
