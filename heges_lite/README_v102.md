# Heges Lite v1.0.2 — True Sculpt Material Fix

This patch fixes the scanner's **Solid Mesh** appearance. It does **not** touch Finger VFX v1.1, your Python virtual environments, or the original v0.8/v1.0 scanner files.

## What changed

- Solid Mesh uses **PyQtGraph's 3D `shaded` mesh shader**, with one opaque uniform material color (not photo-sampled vertex color). This is closer to the earliest Heges Lite shaded solid material.
- **No webcam texture**, no grayscale camera brightness, no webcam RGB-dependent vertex colors are sent to GLMeshItem. The webcam remains the input for AI depth estimation only.
- Geometry is spatially smoothed to reduce tiny texture-correlated AI depth variations that can make facial hair and clothing look embossed like a photo. Coarse facial 3D shape is retained where the AI estimates it correctly.
- Optional **Subject-only cutout** is ON for the sculpt preset. It estimates a central subject using *depth only* and removes background triangles. This heuristic depends on foreground/background depth contrast, and falls back to the full mesh when the scene is ambiguous. Turn it OFF if it cuts off important parts.
- Clay, white plaster, dark graphite, warm sandstone, and blue ceramic. Materials are uniform colors; the 3D shading comes from surface normals, NOT from camera pixels.
- Scanner startup **cannot silently fall back to old v0.8** if you forgot a file. An explicit error is shown instead. The old scanner is still available with `--legacy`.
- Unchanged: White Points, scanner geometry export, Finger VFX, hand-tracking mode, existing models and Python environments.

This is still a **2.5D single-view AI depth reconstruction**. It cannot accurately infer geometry behind your head or show a watertight full bust without a more sophisticated face reconstruction pipeline.

## Install (on your working v1.1 project)

1. Close Heges Lite. Back up your working project folder before copying.
2. Extract the ZIP. Copy these files to:
   `C:\universal_project\3d tracing\heges_lite`
3. **Replace `scanner_host.py`** when Windows prompts. Keep your `.venv`, `.venv_finger`, `finger_vfx.py`, `finger_core.py`, `finger_tracking_v11.py`, `heges_launcher.py`, and the older `live_surface_v10.py` / `live_surface_v08.py` unchanged.
4. Open a PowerShell terminal in that folder and verify the **exact** scanner script that's selected:

   ```powershell
   .\.venv\Scripts\python.exe scanner_host.py --check-import
   ```
   It MUST print a path ending in **`live_surface_v102.py`**. Otherwise you've copied into the wrong folder or are running an older project.
5. Run the normal dual-mode launcher:

   ```powershell
   .\.venv\Scripts\python.exe heges_launcher.py
   ```

   Or double-click **`START_TRUE_SCULPT.bat`** to directly open the new scanner.
6. Choose **3D Scanner → Rendered sculpture / SOLID 3D SCULPT · NO CAMERA TEXTURE**. The window title/header MUST mention **v1.0.2**.
7. Pick **Matte clay**, adjust **Depth relief** (~70–85), and rotate the mesh with your mouse. Disable **Subject-only cutout** if it chops off parts of your body.

## Troubleshooting

- **It still looks exactly like the grayscale photo:** Confirm the scanner title is **v1.0.2**. Confirm the Visualization dropdown says **SOLID 3D SCULPT · NO CAMERA TEXTURE**. `Grayscale dots` and White Points are intentionally different modes.
- **It looks like a flat front-facing cardboard cutout:** That is the limitation of monocular depth (single-view 2.5D). Rotate to see how much depth was inferred. A full-head reconstruction requires further development/multiview processing.
- **It still shows the wall:** The depth-only cutout may have determined that foreground and background are too ambiguous. Try a plain background with you a little farther from it; disable/enable the checkbox to compare. Real person segmentation would require an additional mask model.
- **Parts disappear or silhouette is wrong:** Uncheck **Subject-only cutout**.
- **Sculpt is too smooth:** Lower spatial denoise to Natural and increase Sculpt feature emphasis *slightly*; high values can bring back photo-like embossed noise.
- **v1.0.2 OpenGL error / very dark mesh:** Run from VS Code terminal and send the full traceback or a screenshot. OpenGL GPU shader behavior cannot be fully tested in this headless environment.

### Rollback

Previous v1.0 scanner (no delete/uninstall needed):

```powershell
.\.venv\Scripts\python.exe live_surface_v10.py
```

Original v0.8 scanner:

```powershell
.\.venv\Scripts\python.exe scanner_host.py --legacy
```

Rollback whole launcher selection by restoring the old `scanner_host.py` file from your backup.

## Tests

- 10 new CPU-only tests (mesh material invariance, subject masking, geometric smoothing, GL call contract, explicit scanner routing).
- Previous v1.1 source bundle's 77 existing offline tests also passed unchanged in this environment.
- **Not tested on your actual Windows webcam / OpenGL driver yet**. This is a reversible update, not a claim of verified Windows rendering.
