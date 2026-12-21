# Heges Lite v1.0.3 — Balanced Sculpt Lighting Patch

This patch fixes the one-sided/left-only lighting in True Sculpt mode.

## What changed
- Removed hidden built-in OpenGL side-lighting from Solid Mesh.
- Added balanced CPU-side studio shading using geometry normals only.
- No webcam texture or grayscale image is used for the solid mesh.
- Existing White Points and Finger VFX are untouched.

## Install
1. Close Heges Lite.
2. Copy `live_surface_v103.py` and `scanner_host.py` into your existing `heges_lite` folder.
3. Replace the old files when prompted.
4. Run:
   `.\.venv\Scripts\python.exe scanner_host.py --check-import`
   It should report `live_surface_v103.py`.
5. Launch normally:
   `.\.venv\Scripts\python.exe heges_launcher.py`

## Recommended starting settings
- Material: Matte clay
- Studio key light left/right: -18
- Studio light low/high: 38
- Studio light intensity: 84

## Rollback
Run:
`.\.venv\Scripts\python.exe scanner_host.py --legacy`

## Notes
This patch is designed for the existing v1.0.2 / v1.1 project folder.
