"""Heges Lite v1.0.3: balanced studio lighting for true sculpt materials, original White Points.

Run in the EXISTING heges_lite folder using the project's .venv.
Python 3.12 | PySide6 | pyqtgraph | OpenCV | NumPy | PyTorch | Transformers.
This intentionally does not import older geometry.py or depth_model.py, since
those had incompatible conventions and a fixed low AI input resolution.
"""
from __future__ import annotations

import json
import sys
import time
import threading
from dataclasses import dataclass
from pathlib import Path

from heges_sculpt_v102 import MATERIALS, smooth_sculpt, subject_mask, material_color

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph.opengl as gl

DETAILS = (
    (392, 294, 6, 8),    # Fast: inference W,H, points stride, mesh stride
    (518, 392, 4, 7),    # Balanced
    (616, 462, 3, 6),    # Detailed
    (700, 518, 2, 5),    # Ultra
)
# 8x8 ordered screen-space dither, anchored to image pixels, never to time.
BAYER8 = np.array([
    [0,48,12,60,3,51,15,63], [32,16,44,28,35,19,47,31],
    [8,56,4,52,11,59,7,55], [40,24,36,20,43,27,39,23],
    [2,50,14,62,1,49,13,61], [34,18,46,30,33,17,45,29],
    [10,58,6,54,9,57,5,53], [42,26,38,22,41,25,37,21],
], dtype=np.float32) / 64.0

@dataclass
class Surface:
    xyz: np.ndarray
    rgb: np.ndarray
    lum: np.ndarray
    edge: np.ndarray
    faces: np.ndarray
    u: np.ndarray
    v: np.ndarray
    width: int
    height: int
    mesh: bool
    # Cached input is never shown as a photographic overlay; used for
    # rescanning the geometry locally when changing sliders while Frozen.
    depth_map: np.ndarray | None = None
    source_rgb: np.ndarray | None = None


def clean_depth(raw: np.ndarray, width: int, height: int,
                smooth: int = 1, border: int = 16) -> np.ndarray:
    """Spatial processing only. Does NOT blend different video frames."""
    depth = np.asarray(raw, dtype=np.float32).squeeze()
    if depth.ndim != 2:
        raise ValueError('AI depth must be a 2D array')
    if depth.shape != (height, width):
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)
    finite = np.isfinite(depth)
    if not np.any(finite):
        raise ValueError('Depth estimation returned no finite values')
    fill = float(np.median(depth[finite]))
    depth = np.where(finite, depth, fill).astype(np.float32)
    # Relative only; outliers otherwise blow up the z-range.
    lo, hi = np.percentile(depth, (2, 98))
    depth = np.clip((depth - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)
    depth = cv2.medianBlur(depth, 3)
    configs = ((3, .022, 2), (5, .055, 3), (7, .09, 4))
    dia, sigma_col, sigma_space = configs[int(np.clip(smooth, 0, 2))]
    depth = cv2.bilateralFilter(depth, dia, sigma_col, sigma_space)
    if border > 0:
        # Smooth extreme-edge z only; NEVER cut or scale the XY surface.
        radius = min(int(border), min(width, height) // 3)
        blurred = cv2.GaussianBlur(depth, (0, 0), sigmaX=2.5)
        xdist = np.minimum(np.arange(width), np.arange(width)[::-1])
        ydist = np.minimum(np.arange(height), np.arange(height)[::-1])
        dist = np.minimum(ydist[:, None], xdist[None, :]).astype(np.float32)
        mix = np.clip(1.0 - dist / max(radius, 1), 0.0, 1.0) * 0.60
        depth = depth * (1.0 - mix) + blurred * mix
    return np.ascontiguousarray(depth, np.float32)


def make_surface(rgb: np.ndarray, depth: np.ndarray, *, stride: int,
                 mesh: bool, relief: float, join: float, cutout: bool = False) -> Surface:
    """Full image grid including the last row and column: no border holes."""
    h, w = rgb.shape[:2]
    if depth.shape != (h, w):
        raise ValueError('Depth and camera image resolution disagree')
    xs = np.unique(np.r_[np.arange(0, w, stride), w-1]).astype(np.int32)
    ys = np.unique(np.r_[np.arange(0, h, stride), h-1]).astype(np.int32)
    u, v = np.meshgrid(xs, ys)
    sampled = depth[v, u]
    focal = float(max(w, h))
    # Stable orthographic XY. Near objects do not balloon at screen edges.
    xpos = (u.astype(np.float32) - (w-1)/2) / focal
    zpos = - (v.astype(np.float32) - (h-1)/2) / focal
    ypos = 1.0 + (0.05 + 0.72 * relief) * (0.5 - sampled)
    xyz = np.stack([xpos, ypos, zpos], axis=-1).reshape(-1, 3).astype(np.float32)
    if mesh:
        # CRITICAL: no webcam photo/luminance/edge/RGB contributes to mesh.
        # Neutral export colors, geometry-only normals and virtual lighting.
        colors = np.empty((len(xyz), 3), np.uint8)
        colors[:] = (216, 218, 219)
        lum = np.zeros(len(xyz), np.float32)
        edge = np.zeros(len(xyz), np.float32)
    else:
        # Preserve v0.8's original White Points / halftone rendering.
        colors = rgb[v, u].reshape(-1, 3).astype(np.uint8)
        lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        lum = clahe.apply(lum)
        lum = (lum[v, u].reshape(-1).astype(np.float32) / 255.0)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.clip(cv2.magnitude(gx, gy) / 280.0, 0, 1)[v, u].reshape(-1)

    if mesh:
        foreground = subject_mask(depth) if cutout else None
        idx = np.arange(u.size, dtype=np.int32).reshape(u.shape)
        a, b, c, d = idx[:-1,:-1], idx[:-1,1:], idx[1:,:-1], idx[1:,1:]
        za, zb, zc, zd = sampled[:-1,:-1], sampled[:-1,1:], sampled[1:,:-1], sampled[1:,1:]
        # Reject ONLY substantial depth jumps, not the entire boundary.
        threshold = 0.055 + 0.34 * float(join)
        f1ok = (np.maximum.reduce((za, zb, zc))-np.minimum.reduce((za, zb, zc))) < threshold
        f2ok = (np.maximum.reduce((zb, zc, zd))-np.minimum.reduce((zb, zc, zd))) < threshold
        if foreground is not None:
            fm = foreground[v, u]
            f1ok &= fm[:-1,:-1] & fm[1:,:-1] & fm[:-1,1:]
            f2ok &= fm[:-1,1:] & fm[1:,:-1] & fm[1:,1:]
        faces = np.concatenate([
            np.column_stack([a[f1ok],c[f1ok],b[f1ok]]),
            np.column_stack([b[f2ok],c[f2ok],d[f2ok]])
        ]).astype(np.int32)
    else:
        faces = np.empty((0, 3), np.int32)
    return Surface(xyz, colors, lum, edge.astype(np.float32), faces,
                   u.ravel().copy(), v.ravel().copy(), w, h, mesh)


def white_dot_mask(surface: Surface, *, contrast=66, edge_boost=38,
                   background=24, darkness=False, pattern=0) -> np.ndarray:
    """Binary white pixels, not transparent blended spots (prevents double image)."""
    L = surface.lum
    c = contrast / 100.0
    b = background / 100.0
    # Distinguish photographed bright features from the dark background.
    if darkness:
        base = np.clip(1.0 - L, 0, 1)
    else:
        base = np.clip((L - 0.08) / 0.92, 0, 1)
    base = np.power(base, max(.36, 1.40 - 0.90 * c))
    edge = surface.edge
    density = 0.015 + 0.77 * base + 0.45 * (edge_boost / 100.0) * edge
    # Flat, uninformative dark background becomes nearly empty.
    density *= np.clip(1.0 - b * (1.0 - base) * (1.0 - edge), 0, 1)
    density = np.clip(density, 0, 1)
    # Sample-anchored Bayer phase, not an animated/noisy random threshold.
    step_hint = max(1, int(round(surface.width / max(1, len(np.unique(surface.u))))))
    bx = (surface.u // step_hint) % 8
    by = (surface.v // step_hint) % 8
    if pattern == 1:
        # Stable per-pixel pseudo-random grain breaks 8x8 regular moire bands.
        # Fixed for each image pixel, so it cannot sparkle between frames.
        bx64 = (surface.u // step_hint).astype(np.int64)
        by64 = (surface.v // step_hint).astype(np.int64)
        hashval = ((bx64 * 374761393 + by64 * 668265263) & 0xffffffff)
        hashval ^= hashval >> 13
        hashval = (hashval * 1274126177) & 0xffffffff
        threshold = (hashval & 65535).astype(np.float32) / 65536.0
    else:
        threshold = BAYER8[by, bx]
    keep = density > threshold
    return keep




def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, np.float32)
    if arr.size == 0:
        return arr.reshape(-1, 3)
    lengths = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(lengths, 1e-6, None)


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices, np.float32)
    faces = np.asarray(faces, np.int32)
    if len(vertices) == 0:
        return np.empty((0, 3), np.float32)
    if len(faces) == 0:
        normals = np.zeros_like(vertices, np.float32)
        normals[:, 1] = 1.0
        return normals
    tris = vertices[faces]
    face_normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]).astype(np.float32)
    face_normals = _normalize_rows(face_normals)
    normals = np.zeros_like(vertices, np.float32)
    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)
    normals = _normalize_rows(normals)
    # Force the majority of normals to face the scanner/front direction.
    if float(np.mean(normals[:, 1])) < 0.0:
        normals *= -1.0
    return normals


def studio_vertex_colors(vertices: np.ndarray, faces: np.ndarray, material_rgba,
                         light_x: int, light_z: int, strength: int) -> np.ndarray:
    """Balanced CPU-side shading to avoid the one-sided built-in GL light.

    No webcam RGB is used. Colors depend only on geometry normals + the chosen
    material and virtual studio-light sliders.
    """
    vertices = np.asarray(vertices, np.float32)
    faces = np.asarray(faces, np.int32)
    if len(vertices) == 0:
        return np.empty((0, 4), np.float32)
    normals = compute_vertex_normals(vertices, faces)
    base = np.asarray(material_rgba[:3], np.float32)
    alpha = float(material_rgba[3] if len(material_rgba) > 3 else 1.0)

    lx = float(np.clip(light_x / 100.0, -1.0, 1.0))
    lz = float(np.clip(light_z / 100.0, -1.0, 1.0))
    s = float(np.clip(strength / 150.0, 0.0, 1.0))

    lights = _normalize_rows(np.array([
        [lx,         1.05,  0.20 + 0.60 * lz],   # key light
        [-0.55 * lx, 0.95,  0.12 + 0.35 * lz],   # fill light
        [0.0,        0.80,  0.95],               # front-top readability
        [0.0,        0.55, -0.65],               # soft lower fill / chin rescue
    ], dtype=np.float32))

    dots = [np.clip(normals @ light, 0.0, 1.0) for light in lights]
    ambient = 0.50 - 0.08 * s
    shade = (ambient
             + (0.26 + 0.16 * s) * dots[0]
             + (0.20 + 0.10 * s) * dots[1]
             + (0.16 + 0.06 * s) * dots[2]
             + 0.10 * dots[3])

    # Gently prefer the front-facing surface so the face remains readable.
    front = np.clip(normals @ np.array([0.0, 1.0, 0.0], np.float32), 0.0, 1.0)
    shade += 0.12 * front * front
    shade = np.clip(shade, 0.18, 1.0)

    rgb = np.clip(base[None, :] * (0.34 + 0.66 * shade[:, None]), 0.0, 1.0)
    alpha_col = np.full((len(rgb), 1), alpha, np.float32)
    return np.ascontiguousarray(np.concatenate([rgb, alpha_col], axis=1), np.float32)


class DepthModel:
    """Actually respects requested inference size; older depth_model.py didn't."""
    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model_id = 'depth-anything/Depth-Anything-V2-Small-hf'
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()

    def predict(self, rgb, ai_w, ai_h):
        from PIL import Image
        import torch.nn.functional as F
        # Pass actual desired size: this was silently ignored by earlier versions.
        batch = self.processor(images=Image.fromarray(rgb), return_tensors='pt',
                               size={'height': int(ai_h), 'width': int(ai_w)})
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with self.torch.inference_mode():
            pred = self.model(**batch).predicted_depth
            pred = F.interpolate(pred.unsqueeze(1), size=rgb.shape[:2],
                                 mode='bicubic', align_corners=False)
        return pred.squeeze().detach().float().cpu().numpy().astype(np.float32)


class Scanner(QtCore.QThread):
    preview = QtCore.Signal(object)
    surface = QtCore.Signal(object, int)
    message = QtCore.Signal(str)
    failure = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self.alive = threading.Event(); self.alive.set()
        self.scanning = threading.Event()
        self.ack = threading.Event(); self.ack.set()
        self.lock = threading.Lock()
        self.version = 0
        self.cfg = dict(quality=2, smoothing=1, border=16, relief=0.35,
                        continuity=0.68, mode=0, camera=0, point_stride=3,
                        mesh_stride=6, fps=7, pad=32, feature=0.20, cutout=True)

    def set_config(self, **changes):
        with self.lock:
            if any(self.cfg.get(k) != v for k, v in changes.items()):
                self.cfg.update(changes)
                self.version += 1

    def snapshot(self):
        with self.lock:
            return self.cfg.copy(), self.version

    def run(self):
        cfg, _ = self.snapshot()
        source = cfg['camera']
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY)
        if not cap.isOpened():
            self.failure.emit(f'Cannot open webcam {source}')
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        estimator = None
        last_update = 0.0
        try:
            while self.alive.is_set():
                ok, bgr = cap.read()
                if not ok:
                    self.msleep(70)
                    continue
                # Video is used solely as AI input. Do not show a webcam preview.
                now = time.monotonic()
                if not self.scanning.is_set():
                    self.msleep(28)
                    continue
                cfg, version = self.snapshot()
                # Only one unrendered 3D frame in flight. UI can never pile up scans.
                if not self.ack.is_set() or now - last_update < 1.0/max(1,cfg['fps']):
                    self.msleep(12)
                    continue
                last_update = now
                ai_w, ai_h, _, _ = DETAILS[cfg['quality']]
                # Model sees the same aspect ratio as the physical video frame.
                rgb = cv2.cvtColor(cv2.resize(bgr, (640, 480)), cv2.COLOR_BGR2RGB)
                if estimator is None:
                    self.message.emit('Loading Depth Anything V2...')
                    estimator = DepthModel()
                    self.message.emit('Depth AI ready (GPU)' if str(estimator.device).startswith('cuda')
                                      else 'Depth AI ready (CPU)')
                pad = cfg['pad']
                extended = cv2.copyMakeBorder(rgb, pad,pad,pad,pad, cv2.BORDER_REPLICATE) if pad else rgb
                predicted = estimator.predict(extended, ai_w, ai_h)
                if pad:
                    predicted = predicted[pad:pad+480, pad:pad+640]
                d = clean_depth(predicted, 640, 480, cfg['smoothing'], cfg['border'])
                if version != self.snapshot()[1] or not self.scanning.is_set():
                    continue
                mesh = cfg['mode'] >= 3
                stride = cfg['mesh_stride'] if mesh else cfg['point_stride']
                sculpted = smooth_sculpt(d, cfg['smoothing'], cfg['feature']) if mesh else d
                surface = make_surface(rgb, sculpted, stride=stride, mesh=mesh,
                                       relief=cfg['relief'], join=cfg['continuity'],
                                       cutout=cfg['cutout'] if mesh else False)
                surface.depth_map = d
                surface.source_rgb = rgb
                self.ack.clear()
                self.surface.emit(surface, version)
        except Exception as exc:
            self.scanning.clear()
            self.failure.emit(f'{type(exc).__name__}: {exc}')
        finally:
            cap.release()

    def stop(self):
        self.scanning.clear(); self.alive.clear(); self.ack.set()


class App(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Heges Lite v1.0.3 | TRUE SCULPT (Balanced Light)')
        self.resize(1340, 830)
        self.surface_data = None
        self.point_item = None
        self.mesh_item = None
        self.auto_fit = True
        self._loading = False
        self._last_style = None
        self.cached_rgb = None
        self.cached_depth = None
        self._geom_cache_key = None
        self.setStyleSheet('''
          QWidget{background:#141b23;color:#ecf2f7;font:12px Segoe UI;}
          QPushButton{background:#28475f;border:0;border-radius:5px;padding:8px;}
          QPushButton:hover{background:#3c6684;}
          QComboBox,QSpinBox{background:#243747;padding:6px;}
          QScrollArea{border:0;}
        ''')
        root = QtWidgets.QWidget(); self.setCentralWidget(root)
        outer = QtWidgets.QHBoxLayout(root)
        scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(435); scroll.setMaximumWidth(480)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        sidebar = QtWidgets.QWidget(); self.sidebar = QtWidgets.QVBoxLayout(sidebar)
        scroll.setWidget(sidebar); outer.addWidget(scroll)
        header = QtWidgets.QLabel('HEGES LITE v1.0.3  /  TRUE SCULPT MATERIAL')
        header.setStyleSheet('font-size:16px;font-weight:bold;color:#d7eaff;')
        self.sidebar.addWidget(header)
        explain = QtWidgets.QLabel(
            'WEBCAM  →  AI DEPTH  →  3D GEOMETRY  →  VIRTUAL LIGHT\n'
            'Solid sculpt: real shaded 3D mesh, no webcam colors.\n'
            'White Points stays exactly as before.')
        explain.setWordWrap(True)
        explain.setStyleSheet('color:#91acc2;line-height:1.3;')
        self.sidebar.addWidget(explain)
        br = QtWidgets.QHBoxLayout()
        self.start = QtWidgets.QPushButton('Start')
        self.freeze = QtWidgets.QPushButton('Freeze')
        self.clear = QtWidgets.QPushButton('Clear')
        self.front = QtWidgets.QPushButton('Front View')
        for b in (self.start,self.freeze,self.clear,self.front): br.addWidget(b)
        self.sidebar.addLayout(br)
        self.preset = self.combo('Preset', ['Original White Points', 'Moving object · no ghosts',
                                           'Rendered sculpture · deep relief', 'Custom'], 0)
        self.mode = self.combo('Visualization', ['White dots · original',
                                                'White ink · shadows', 'Grayscale dots · NOT solid mesh',
                                                'SOLID 3D SCULPT · NO CAMERA TEXTURE', 'Geometry wireframe'], 0)
        self.quality = self.combo('AI inference detail (real model resolution)',
                                  ['Fast 392×294', 'Balanced 518×392', 'Detailed 616×462',
                                   'Ultra 700×518'], 2)
        self.point_stride = self.combo('Point density', ['Very dense · 2 px', 'Dense · 3 px',
                                                        'Normal · 4 px'], 1)
        self.mesh_stride = self.combo('Solid mesh density (lower is faster)',
                                     ['Fast · 8 px','Balanced · 6 px','Dense · 5 px','Ultra · 4 px'], 1)
        self.material = self.combo('3D material · virtual light ONLY', [m[0] for m in MATERIALS], 0)
        self.smoothing = self.combo('Spatial depth denoise', ['Sharp','Natural','Smooth'], 1)
        self.contrast = self.slider('White dot contrast',0,100,66)
        self.edge = self.slider('Face edge emphasis',0,100,38)
        self.bg = self.slider('Suppress unimportant background',0,100,24)
        self.point_size = self.slider('Point size (pixels)',1,4,1)
        self.pattern = self.combo('White dot pattern', ['Ordered halftone','Fine grain (less banding)'],1)
        self.relief = self.slider('3D depth relief',0,100,82)
        self.feature = self.slider('Sculpt feature emphasis',0,100,20)
        self.cutout = QtWidgets.QCheckBox('Subject-only cutout (AI depth, no photograph)')
        self.cutout.setChecked(True)
        self.sidebar.addWidget(self.cutout)
        self.light_x = self.slider('Studio key light · left / right',-100,100,-18)
        self.light_z = self.slider('Studio light · low / high',-100,100,38)
        self.light_strength = self.slider('Studio light intensity',0,150,84)
        self.border = self.slider('Border depth smoothing (pixels)',0,48,16)
        self.continuity = self.slider('Mesh continuity',0,100,68)
        self.max_fps = self.combo('Maximum scan updates', ['3 FPS','5 FPS','7 FPS','10 FPS'],2)
        self.sidebar.addWidget(QtWidgets.QLabel('Tip: Freeze, then adjust material, depth and lighting live.'))
        er = QtWidgets.QHBoxLayout()
        self.png = QtWidgets.QPushButton('Save PNG')
        self.obj = QtWidgets.QPushButton('Export OBJ')
        self.ply = QtWidgets.QPushButton('Export PLY')
        for b in (self.png,self.obj,self.ply): er.addWidget(b)
        self.sidebar.addLayout(er)
        sr = QtWidgets.QHBoxLayout()
        self.save_btn = QtWidgets.QPushButton('Save settings')
        self.load_btn = QtWidgets.QPushButton('Load settings')
        sr.addWidget(self.save_btn); sr.addWidget(self.load_btn)
        self.sidebar.addLayout(sr)
        self.status = QtWidgets.QLabel('Ready.'); self.status.setWordWrap(True)
        self.sidebar.addWidget(self.status); self.sidebar.addStretch()
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor((2,3,7))
        outer.addWidget(self.view,1)
        self.reset_view()
        self.worker = Scanner()
        self.worker.surface.connect(self.on_surface)
        self.worker.message.connect(self.status.setText)
        self.worker.failure.connect(self.on_error)
        self.worker.start()
        self.start.clicked.connect(self.on_start)
        self.freeze.clicked.connect(self.on_freeze)
        self.clear.clicked.connect(self.on_clear)
        self.front.clicked.connect(self.reset_view)
        self.png.clicked.connect(self.save_png)
        self.obj.clicked.connect(self.export_obj)
        self.ply.clicked.connect(self.export_ply)
        self.save_btn.clicked.connect(self.save_settings)
        self.load_btn.clicked.connect(self.load_settings)
        self.preset.currentIndexChanged.connect(self.apply_preset)
        for control in self.controls().values():
            if isinstance(control, QtWidgets.QComboBox):
                control.currentIndexChanged.connect(self.control_changed)
            else:
                control.valueChanged.connect(self.control_changed)
        self.cutout.toggled.connect(self.control_changed)
        self.apply_preset(2)

    def combo(self, name, options, index=0):
        self.sidebar.addWidget(QtWidgets.QLabel(name))
        combo = QtWidgets.QComboBox(); combo.addItems(options); combo.setCurrentIndex(index)
        self.sidebar.addWidget(combo); return combo

    def slider(self,name,a,b,value):
        label=QtWidgets.QLabel(f'{name}: {value}')
        self.sidebar.addWidget(label)
        slide=QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slide.setRange(a,b); slide.setValue(value)
        slide.valueChanged.connect(lambda v, lbl=label, n=name: lbl.setText(f'{n}: {v}'))
        self.sidebar.addWidget(slide); return slide

    def controls(self):
        return {'mode':self.mode,'quality':self.quality,'point_stride':self.point_stride,
                'mesh_stride':self.mesh_stride,'smoothing':self.smoothing,'material':self.material,
                'contrast':self.contrast,'edge':self.edge,'bg':self.bg,
                'point_size':self.point_size,'pattern':self.pattern,'relief':self.relief,
                'feature':self.feature,'light_x':self.light_x,'light_z':self.light_z,
                'light_strength':self.light_strength,
                'border':self.border,'continuity':self.continuity,'max_fps':self.max_fps}

    def settings(self):
        result = {k:(c.currentIndex() if isinstance(c,QtWidgets.QComboBox) else c.value())
                  for k,c in self.controls().items()}
        result['cutout'] = self.cutout.isChecked()
        return result

    def apply_values(self, values):
        self._loading=True
        try:
            for key, value in values.items():
                if key not in self.controls(): continue
                widget=self.controls()[key]
                if isinstance(widget,QtWidgets.QComboBox):
                    widget.setCurrentIndex(int(np.clip(value,0,widget.count()-1)))
                else:
                    widget.setValue(int(np.clip(value,widget.minimum(),widget.maximum())))
            if 'cutout' in values:
                self.cutout.setChecked(bool(values['cutout']))
        finally:
            self._loading=False
            self.control_changed()

    def apply_preset(self, choice):
        if choice == 3: return
        defaults=dict(mode=0,quality=2,point_stride=1,mesh_stride=1,
                      smoothing=1,contrast=66,edge=38,bg=24,point_size=1,pattern=1,
                      relief=35,feature=20,light_x=-18,light_z=38,
                      light_strength=84,material=0,border=16,continuity=60,max_fps=2)
        if choice == 1:
            defaults.update(quality=1,smoothing=0,bg=18,point_stride=2,max_fps=3)
        elif choice == 2:
            defaults.update(mode=3,quality=2,mesh_stride=1,smoothing=2,
                            relief=82,feature=20,continuity=62,max_fps=2,cutout=True)
        self.apply_values(defaults)

    def control_changed(self,*_):
        if self._loading: return
        values=self.settings()
        cfg=dict(quality=values['quality'], smoothing=values['smoothing'],
                 border=values['border'], relief=values['relief']/100.,
                 feature=values['feature']/100.,
                 continuity=values['continuity']/100.,mode=values['mode'],
                 point_stride=[2,3,4][values['point_stride']],
                 mesh_stride=[8,6,5,4][values['mesh_stride']],
                 fps=[3,5,7,10][values['max_fps']], cutout=values['cutout'])
        self.worker.set_config(**cfg)
        # Geometry may be re-sculpted from the cached *single* depth frame,
        # including while frozen; never asks the camera for another photo.
        self.resculpt_cached()

    @staticmethod
    def geometry_key(values):
        return tuple(values[k] for k in
                     ('mode', 'point_stride', 'mesh_stride', 'relief',
                      'feature', 'continuity', 'smoothing', 'cutout'))

    def resculpt_cached(self):
        if self.cached_rgb is None or self.cached_depth is None:
            self.draw_surface()
            return
        values = self.settings()
        key = self.geometry_key(values)
        if key == self._geom_cache_key and self.surface_data is not None:
            # Lighting and white-point sliders don't rebuild the geometry.
            self.draw_surface()
            return
        mesh = values['mode'] >= 3
        stride = [8,6,5,4][values['mesh_stride']] if mesh else [2,3,4][values['point_stride']]
        depth = smooth_sculpt(self.cached_depth, values['smoothing'], values['feature']/100.) if mesh else self.cached_depth
        self.surface_data = make_surface(self.cached_rgb,depth,stride=stride,
                                         mesh=mesh,relief=values['relief']/100.,
                                         join=values['continuity']/100.,cutout=values['cutout'] if mesh else False)
        self._geom_cache_key = key
        self.draw_surface()

    def on_surface(self,surface,version):
        try:
            if version == self.worker.snapshot()[1] and self.worker.scanning.is_set():
                self.cached_rgb = surface.source_rgb
                self.cached_depth = surface.depth_map
                self.surface_data = surface
                self._geom_cache_key = self.geometry_key(self.settings())
                self.draw_surface()
                if self.auto_fit:
                    self.reset_view(); self.auto_fit=False
                self.status.setText(f'LIVE: {len(surface.xyz):,} vertices; {len(surface.faces):,} triangles')
        finally:
            self.worker.ack.set()

    def draw_surface(self):
        surface = self.surface_data
        if surface is None:
            if self.point_item is not None:
                self.view.removeItem(self.point_item); self.point_item=None
            if self.mesh_item is not None:
                self.view.removeItem(self.mesh_item); self.mesh_item=None
            return
        mode=self.mode.currentIndex()
        if mode < 3:
            if self.mesh_item is not None:
                self.view.removeItem(self.mesh_item); self.mesh_item=None
            if surface.mesh:
                # Wait for freshly reconstructed point data instead of rendering
                # outdated mesh-LOD data and falsely claiming more point density.
                return
            if mode in (0,1):
                mask=white_dot_mask(surface, contrast=self.contrast.value(),
                                   edge_boost=self.edge.value(), background=self.bg.value(),
                                   darkness=(mode==1), pattern=self.pattern.currentIndex())
                points=surface.xyz[mask]
                colors=(1.,1.,1.,1.)  # strictly WHITE, fully opaque, depth-tested
            else:
                points=surface.xyz
                l=surface.lum.clip(0,1)
                colors=np.ascontiguousarray(np.column_stack([l,l,l,np.ones(len(l))]),np.float32)
            points=np.ascontiguousarray(points,np.float32)
            if self.point_item is None:
                self.point_item=gl.GLScatterPlotItem(pos=points,color=colors,
                    size=self.point_size.value(),pxMode=True,glOptions='opaque')
                self.view.addItem(self.point_item)
            else:
                self.point_item.setData(pos=points,color=colors,size=self.point_size.value(),pxMode=True)
        else:
            if self.point_item is not None:
                self.view.removeItem(self.point_item); self.point_item=None
            if not surface.mesh:
                return
            # FIRST-VERSION-STYLE PURE MATERIAL RENDERER.
            # There are zero RGB-dependent vertex/face colors, and NO video
            # texture. PyQtGraph's 3D shader lights geometric mesh normals.
            # This is intentionally different from the photo-like v1.0
            # per-vertex grayscale normal colors.
            vertices=np.ascontiguousarray(surface.xyz,np.float32)
            faces=np.ascontiguousarray(surface.faces,np.int32)
            material = material_color(self.material.currentIndex())
            vcolors = studio_vertex_colors(vertices, faces, material,
                                           self.light_x.value(),
                                           self.light_z.value(),
                                           self.light_strength.value())
            if self.mesh_item is None or self._last_style != mode:
                if self.mesh_item is not None:
                    self.view.removeItem(self.mesh_item)
                # shader=None means no hidden OpenGL side-lighting. We provide
                # balanced shading ourselves through geometry-only vertex colors.
                self.mesh_item=gl.GLMeshItem(drawFaces=mode==3,drawEdges=mode==4,
                    smooth=True, computeNormals=False, shader=None,
                    color=material, edgeColor=(.60,.82,1.,1), glOptions='opaque')
                self.view.addItem(self.mesh_item)
                self._last_style=mode
            self.mesh_item.setColor(material)
            self.mesh_item.setMeshData(vertexes=vertices,faces=faces,vertexColors=vcolors)

    def reset_view(self):
        s=self.surface_data
        if s is not None and len(s.xyz):
            lo,hi=np.percentile(s.xyz,[5,95],axis=0)
            center=(lo+hi)/2
            size=max(float(hi[0]-lo[0]),float(hi[2]-lo[2]))
            distance=float(np.clip(size*1.9,1.25,7.0))
        else:
            center=[0.,1.,0.];distance=2.5
        self.view.setCameraPosition(
            pos=QtGui.QVector3D(*[float(x) for x in center]),
            distance=distance,elevation=0,azimuth=-90)

    def on_start(self):
        self.worker.scanning.set(); self.status.setText('Scanning...')
    def on_freeze(self):
        self.worker.scanning.clear(); self.worker.set_config(freeze_revision=time.monotonic())
        self.worker.ack.set(); self.status.setText('Frozen. Rotate/export.')
    def on_clear(self):
        self.worker.set_config(clear_revision=time.monotonic())
        self.surface_data=None; self.cached_rgb=None; self.cached_depth=None
        self._geom_cache_key=None; self.auto_fit=True
        self.draw_surface(); self.worker.ack.set(); self.status.setText('Cleared.')
    def on_error(self,error):
        self.status.setText('ERROR: '+error)
        QtWidgets.QMessageBox.warning(self,'Heges Lite',error)
    def settings_path(self):
        return Path(__file__).with_name('heges_lite_v10_settings.json')
    def save_settings(self):
        self.settings_path().write_text(json.dumps(self.settings(),indent=2),encoding='utf-8')
        self.status.setText('Saved settings next to script.')
    def load_settings(self):
        if not self.settings_path().exists():
            self.status.setText('No saved settings yet.'); return
        self.apply_values(json.loads(self.settings_path().read_text(encoding='utf-8')))
        self.status.setText('Loaded settings.')
    def save_png(self):
        name,_=QtWidgets.QFileDialog.getSaveFileName(self,'Save PFP','surface.png','PNG (*.png)')
        if name: self.view.grab().save(name)
    def export_obj(self):
        s=self.surface_data
        if s is None or not len(s.xyz): self.status.setText('Nothing to export.'); return
        if not len(s.faces): self.status.setText('Switch to Solid mesh, scan a frame, then export OBJ.'); return
        name,_=QtWidgets.QFileDialog.getSaveFileName(self,'Save model','surface.obj','OBJ (*.obj)')
        if not name:return
        with open(name,'w',encoding='utf8') as fp:
            for x,y,z in s.xyz: fp.write(f'v {x:.6f} {y:.6f} {z:.6f}\n')
            for a,b,c in s.faces: fp.write(f'f {a+1} {b+1} {c+1}\n')
        self.status.setText('OBJ exported.')
    def export_ply(self):
        s=self.surface_data
        if s is None or not len(s.xyz): self.status.setText('Nothing to export.'); return
        name,_=QtWidgets.QFileDialog.getSaveFileName(self,'Save point cloud','surface.ply','PLY (*.ply)')
        if not name:return
        xyz=s.xyz.astype('<f4')
        pts=np.empty(len(xyz), dtype=[('x','<f4'),('y','<f4'),('z','<f4'),
                                       ('red','u1'),('green','u1'),('blue','u1')])
        for i,key in enumerate(['x','y','z']):pts[key]=xyz[:,i]
        for i,key in enumerate(['red','green','blue']):pts[key]=s.rgb[:,i]
        with open(name,'wb') as fp:
            head=("ply\nformat binary_little_endian 1.0\n"
                  f"element vertex {len(xyz)}\nproperty float x\nproperty float y\n"
                  "property float z\nproperty uchar red\nproperty uchar green\n"
                  "property uchar blue\nend_header\n")
            fp.write(head.encode('ascii'));fp.write(pts.tobytes())
        self.status.setText('PLY exported. True sculpt uses neutral colors, never camera RGB.'
                            if s.mesh else 'Binary PLY exported.')
    def closeEvent(self,event):
        self.worker.stop();self.worker.wait()
        super().closeEvent(event)


def main():
    app=QtWidgets.QApplication(sys.argv)
    window=App();window.show()
    return app.exec()

if __name__=='__main__':
    sys.exit(main())
