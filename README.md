# Heges Lite

Windows-oriented Python webcam experiments: relative-depth 3D surfaces and
MediaPipe two-hand fingertip visual effects, with a PySide6 launcher.

The application source, manifests and tests live in **[`heges_lite/`](heges_lite/)**.
Start with the [application README](heges_lite/README.md) for Python 3.12 setup,
separate scanner/finger environments, model-download behavior, launch commands,
offline tests and limitations. Run application commands from that subdirectory.

The repository deliberately excludes local environments (including
`.venv_finger`), model weights, generated scans/caches and the old distribution
ZIP. Original local data is left untouched. This is a relative-depth visual
experiment, not a calibrated metric or guaranteed watertight 3D scanner.
