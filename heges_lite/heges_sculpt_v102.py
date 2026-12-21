"""Heges Lite v1.0.2: camera-free mesh appearance tools.

The live webcam image is NOT consumed here. Only the 2-D *AI depth array*.
Materials are constant-color 3D materials, not per-pixel / per-vertex photos.
"""
from __future__ import annotations
import cv2
import numpy as np

MATERIALS = (
    ('Matte clay',        (0.78, 0.81, 0.79, 1.0)),
    ('White plaster',     (0.93, 0.94, 0.93, 1.0)),
    ('Dark graphite',     (0.31, 0.35, 0.41, 1.0)),
    ('Warm sandstone',    (0.78, 0.68, 0.55, 1.0)),
    ('Blue ceramic',      (0.47, 0.62, 0.78, 1.0)),
)

def smooth_sculpt(depth: np.ndarray, smoothing: int = 2, detail: float = 0.20) -> np.ndarray:
    """Suppress image-correlated tiny depth folds while retaining facial structure.

    Unlike v1.0, no pixelwise high-frequency embossing is added to the surface.
    The caller supplies clean relative depth after normalization (range 0..1).
    """
    d = np.asarray(depth, np.float32)
    if d.ndim != 2 or min(d.shape) < 4 or not np.isfinite(d).all():
        raise ValueError('Sculpt depth must be a finite HxW array')
    smoothing = int(np.clip(smoothing, 0, 2))
    sigma = (1.4, 2.7, 4.4)[smoothing]
    smooth = cv2.GaussianBlur(d, (0, 0), sigmaX=sigma, sigmaY=sigma)
    # Detail slider is intentionally restrained, so photo-like texture is not
    # sharpened into a fake grayscale photo by lighting normal variations.
    detail = float(np.clip(detail, 0, 1))
    if detail:
        medium = cv2.GaussianBlur(smooth, (0, 0), sigmaX=9, sigmaY=9)
        smooth = smooth + (0.35 * detail) * np.clip(smooth-medium, -0.08, 0.08)
    return np.ascontiguousarray(np.clip(smooth, 0, 1).astype(np.float32))


def subject_mask(depth: np.ndarray) -> np.ndarray:
    """Depth-only optional cutout of a central foreground subject.

    Heuristic, not person segmentation: no RGB image or model dependency.
    If foreground/background separation is ambiguous, return full frame.
    """
    d = np.asarray(depth, np.float32)
    if d.ndim != 2 or min(d.shape) < 32 or not np.isfinite(d).all():
        raise ValueError('Mask depth must be a finite HxW array (min 32px)')
    h,w = d.shape
    yy,xx = np.ogrid[:h,:w]
    center = (((xx-(w-1)*.50)/(w*.17))**2 + ((yy-(h-1)*.43)/(h*.22))**2) < 1
    sides = (xx < w*.12) | (xx > w*.88)
    top = yy < h*.09
    background = sides | top
    foremed = float(np.median(d[center]))
    backmed = float(np.median(d[np.broadcast_to(background,(h,w))]))
    delta = foremed - backmed
    if abs(delta) < .085:
        return np.ones((h,w), np.bool_)
    # Foreground needn't perfectly match center; preserve shoulders and hair.
    threshold = backmed + .33 * delta
    candidate = (d > threshold) if delta > 0 else (d < threshold)
    kernel = np.ones((7,7), np.uint8)
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    if count <= 1:
        return np.ones((h,w), np.bool_)
    # Choose central component instead of a nearby foreground object.
    overlaps = [int(np.count_nonzero((labels == i) & center)) for i in range(1,count)]
    pick = int(np.argmax(overlaps)) + 1
    mask = labels == pick
    ratio = float(np.mean(mask))
    # Conservative fallback; never quietly erase someone's entire scan.
    if ratio < 0.025 or ratio > 0.90 or overlaps[pick-1] < np.count_nonzero(center)*.25:
        return np.ones((h,w), np.bool_)
    return np.ascontiguousarray(mask)


def material_color(index: int):
    return MATERIALS[int(np.clip(index, 0, len(MATERIALS)-1))][1]
