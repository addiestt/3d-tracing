"""Heges Lite v0.7 | detailed portrait reconstruction with face focus.

Place beside the EXISTING depth_model.py and geometry.py.
Install nothing new if Heges Lite v0.6 already runs.
The program reconstructs ONE estimated 2.5D surface, not a metric 360-degree scan.
"""
import inspect
import json
from pathlib import Path
import sys
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import pyqtgraph.opengl as gl
from PySide6 import QtCore, QtGui, QtWidgets

from depth_model import DepthEstimator
from geometry import world_to_view

# Input width, input height, sampling stride, AI width, AI height
DETAILS = [(320, 240, 6, 392, 294),
           (480, 360, 4, 518, 392),
           (640, 480, 3, 686, 518),
           (640, 480, 2, 770, 574)]


@dataclass
class Surface:
    xyz: np.ndarray
    rgb: np.ndarray
    faces: np.ndarray


def normalized_depth(raw, width, height, smooth=1, edge_guard=28):
    """Clean relative depth and damp unstable values at camera-image edges."""
    d = np.asarray(raw, np.float32).squeeze()
    if d.ndim != 2:
        raise ValueError("Depth model must return a two-dimensional image")
    if d.shape != (height, width):
        d = cv2.resize(d, (width, height), interpolation=cv2.INTER_LINEAR)
    finite = np.isfinite(d)
    if not finite.any():
        raise ValueError("Depth model produced no finite values")
    d = np.where(finite, d, np.median(d[finite])).astype(np.float32)
    lo, hi = np.percentile(d, (2, 98))
    d = np.clip((d - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)
    d = cv2.medianBlur(d, 3)
    spec = [(3, .025, 2), (5, .055, 3.5), (7, .10, 5)]
    dia, color, space = spec[smooth]
    d = cv2.bilateralFilter(d, dia, color, space)
    if edge_guard > 0:
        # Keep border vertices, but suppress sharp depth spikes in an adjustable
        # strip near the four borders. No clipping, mirroring or pixel deletion.
        very_smooth = cv2.GaussianBlur(d, (0, 0), sigmaX=5.0)
        ys, xs = np.indices((height, width), dtype=np.float32)
        dist = np.minimum.reduce((xs, width - 1 - xs, ys, height - 1 - ys))
        weight = np.clip(1.0 - dist / float(edge_guard), 0, 1)
        d = d * (1 - weight) + very_smooth * weight
    return np.ascontiguousarray(d, np.float32)


class StableDepth:
    """Never blend across moving edges; OFF gives strictly current-frame depth."""
    def __init__(self):
        self.old_depth = None
        self.old_gray = None

    def reset(self):
        self.old_depth = None
        self.old_gray = None

    def apply(self, depth, rgb, mode):
        # 0=OFF, 1=motion-safe, 2=stationary-only strong.
        if mode == 0:
            self.reset()
            return depth
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        if self.old_depth is None or self.old_depth.shape != depth.shape:
            self.old_depth = depth.copy()
            self.old_gray = gray
            return depth
        image_change = np.abs(gray - self.old_gray)
        depth_change = np.abs(depth - self.old_depth)
        # Expand any detected motion to include BOTH sides of object boundaries.
        motion = ((image_change > (0.025 if mode == 1 else 0.018)) |
                  (depth_change > (0.045 if mode == 1 else 0.03))).astype(np.uint8)
        motion = cv2.dilate(motion, np.ones((13, 13), np.uint8))
        global_motion = np.mean(image_change) > 0.045
        if global_motion:
            motion[:] = 1
        alpha = 0.32 if mode == 1 else 0.65
        blended = alpha * self.old_depth + (1.0 - alpha) * depth
        out = np.where(motion != 0, depth, blended).astype(np.float32)
        self.old_depth = out.copy()
        self.old_gray = gray
        return out


def make_surface(rgb, closeness, stride=2, background=0, join=80,
                 relief=40, perspective=0):
    """Regular camera-grid mesh with stable XY and adjustable shallow depth.

    Unlike the old version, XY does NOT scale wildly with estimated Z by default.
    Orthographic-like XY keeps near-camera subjects stable at the borders.
    """
    height, width = rgb.shape[:2]
    depth = np.asarray(closeness, np.float32)
    if depth.shape != (height, width) or not np.isfinite(depth).all():
        raise ValueError("Depth data does not match RGB frame")
    depth = np.clip(depth, 0, 1)
    z_range = 0.05 + float(relief) / 100.0 * 0.85
    z = 1.0 + z_range * (0.5 - depth)
    xs = np.unique(np.r_[np.arange(0, width, stride), width - 1]).astype(np.int32)
    ys = np.unique(np.r_[np.arange(0, height, stride), height - 1]).astype(np.int32)
    u, v = np.meshgrid(xs, ys)
    zz = z[v, u]
    focal = float(max(width, height)) * .95
    # 0% perspective means stable orthographic screen placement.
    xy_scale = 1.0 + (perspective / 100.0) * (zz - 1.0)
    x = (u - (width - 1) / 2) / focal * xy_scale
    y = (v - (height - 1) / 2) / focal * xy_scale
    xyz_full = np.stack((x, y, zz), axis=-1).reshape(-1, 3).astype(np.float32)

    if background == 0:
        valid = np.ones(u.shape, dtype=bool)
    else:
        # Optional deletion CAN make holes. Left off by default.
        m = np.uint8(depth >= background / 100.0) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        valid = m[v, u] != 0
    good = valid.ravel()
    xyz = xyz_full[good]
    colors = np.ascontiguousarray(rgb[v, u].reshape(-1, 3)[good], np.uint8)
    indices = np.full(u.size, -1, np.int32)
    indices[good] = np.arange(np.count_nonzero(good), dtype=np.int32)
    idx = indices.reshape(u.shape)
    a, b = idx[:-1, :-1], idx[:-1, 1:]
    c, d = idx[1:, :-1], idx[1:, 1:]
    q0, q1, q2, q3 = zz[:-1, :-1], zz[:-1, 1:], zz[1:, :-1], zz[1:, 1:]
    threshold = .01 + (join / 100.0) * max(.1, z_range)
    valid1 = ((a >= 0) & (b >= 0) & (c >= 0) &
              (np.maximum.reduce((q0, q1, q2)) - np.minimum.reduce((q0, q1, q2)) <= threshold))
    valid2 = ((b >= 0) & (c >= 0) & (d >= 0) &
              (np.maximum.reduce((q1, q2, q3)) - np.minimum.reduce((q1, q2, q3)) <= threshold))
    faces = np.concatenate((np.column_stack((a[valid1], b[valid1], c[valid1])),
                            np.column_stack((b[valid2], d[valid2], c[valid2])))).astype(np.int32)
    return Surface(xyz, colors, faces)


def dot_colors(rgb, style, highlight=72, contrast=125):
    """Render dark photographic detail without a uniform-white dot wash."""
    photo = np.asarray(rgb, np.float32) / 255.0
    if style == 1:  # original RGB points
        return np.c_[photo, np.ones(len(photo), np.float32)].astype(np.float32)
    if style == 2:  # white points, retained as an optional comparison
        return np.ones((len(photo), 4), np.float32)
    luminance = .2126 * photo[:, 0] + .7152 * photo[:, 1] + .0722 * photo[:, 2]
    l = np.clip((luminance - .5) * (contrast / 100.0) + .5, .03, highlight / 100.0)
    return np.column_stack((l, l, l, np.ones(len(l)))).astype(np.float32)


class FaceFocus:
    """Optional Haar face ROI. Cropping uses REAL pixels, not invented detail."""
    def __init__(self):
        path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.detector = cv2.CascadeClassifier(path)
        self.old = None

    def reset(self):
        self.old = None

    def crop(self, bgr, zoom=55):
        h, w = bgr.shape[:2]
        if self.detector.empty():
            return bgr, False
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # Scale down for faster face detection, then return to source pixels.
        ratio = min(1.0, 640.0 / max(h, w))
        sm = cv2.resize(gray, None, fx=ratio, fy=ratio) if ratio < 1 else gray
        detections = self.detector.detectMultiScale(
            cv2.equalizeHist(sm), scaleFactor=1.1,
            minNeighbors=5, minSize=(48, 48)
        )
        if len(detections) == 0:
            self.reset()
            return bgr, False
        rect = np.asarray(max(detections, key=lambda r: r[2] * r[3]), np.float32)
        rect /= ratio
        if self.old is not None:
            # The crop moves smoothly instead of jumping between detections.
            rect = .55 * self.old + .45 * rect
        self.old = rect
        x, y, fw, fh = rect
        # High values crop closer. Keep an ample border for forehead and chin.
        crop_h = min(float(h), fh * (2.8 - 1.4 * float(zoom) / 100.0))
        # Always maintain 4:3 aspect ratio for model preprocessing.
        crop_h = min(crop_h, float(w) * 3.0 / 4.0)
        crop_w = crop_h * 4.0 / 3.0
        cx = float(x + fw * .5)
        cy = float(y + fh * .60)
        x0 = int(np.clip(round(cx - crop_w * .5), 0, max(0, w - int(round(crop_w)))))
        y0 = int(np.clip(round(cy - crop_h * .5), 0, max(0, h - int(round(crop_h)))))
        cw = max(1, min(w - x0, int(round(crop_w))))
        ch = max(1, min(h - y0, int(round(crop_h))))
        return bgr[y0:y0 + ch, x0:x0 + cw].copy(), True


def portrait_texture(rgb, clarity=50, sharpness=25, denoise=20):
    """Improve *visible RGB detail* independently of AI depth geometry.

    Mild bilateral denoising -> local luminance contrast (CLAHE) -> unsharp mask.
    Can emphasize camera detail, but cannot recover missing physical surface data.
    """
    source = np.ascontiguousarray(rgb, dtype=np.uint8)
    if not any((clarity, sharpness, denoise)):
        return source
    if denoise:
        filtered = cv2.bilateralFilter(source, 5, 22, 3)
        source = cv2.addWeighted(source, 1.0 - .65 * denoise / 100.0,
                                 filtered, .65 * denoise / 100.0, 0)
    lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    if clarity:
        clahe = cv2.createCLAHE(clipLimit=1.1 + clarity / 100.0 * 1.8,
                                tileGridSize=(8, 8))
        enhanced = clahe.apply(l)
        l = cv2.addWeighted(l, 1.0 - clarity / 100.0 * .78,
                            enhanced, clarity / 100.0 * .78, 0)
    if sharpness:
        blur = cv2.GaussianBlur(l, (0, 0), sigmaX=1.2)
        strength = float(sharpness) / 100.0 * 1.15
        l = cv2.addWeighted(l, 1.0 + strength, blur, -strength, 0)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


class Scanner(QtCore.QThread):
    preview = QtCore.Signal(object)
    camera_info = QtCore.Signal(str)
    surface = QtCore.Signal(object, int)
    status = QtCore.Signal(str)
    error = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self.alive = threading.Event()
        self.alive.set()
        self.scanning = threading.Event()
        self.quality = 2
        self.capture_quality = 0
        self.face_mode = 0
        self.face_zoom = 55
        self.clarity = 55
        self.sharpness = 35
        self.color_denoise = 20
        self.face_cropper = FaceFocus()
        self.smooth = 1
        self.stabilize = 0
        self.background = 0
        self.join = 90
        self.relief = 40
        self.perspective = 0
        self.padding = 16
        self.edge_guard = 28
        self.version = 0
        self.temporal = StableDepth()

    def run(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY)
        if not cap.isOpened():
            self.error.emit('Could not open camera 0. Close other webcam apps.')
            return
        estimator = None
        last_version = -1
        last_capture_quality = -1
        actual_capture_shape = None
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while self.alive.is_set():
                if last_capture_quality != self.capture_quality:
                    cw, ch = [(640, 480), (1280, 720)][self.capture_quality]
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cw)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ch)
                    last_capture_quality = self.capture_quality
                ok, bgr = cap.read()
                if not ok:
                    self.msleep(50)
                    continue
                if actual_capture_shape != bgr.shape[:2]:
                    actual_capture_shape = bgr.shape[:2]
                    self.camera_info.emit(
                        f'Actual webcam capture: {bgr.shape[1]} x {bgr.shape[0]}'
                    )
                # Aspect-preserving preview, even for a 16:9 HD webcam.
                src_h, src_w = bgr.shape[:2]
                scale = min(400 / src_w, 300 / src_h)
                resized = cv2.resize(bgr, (max(1, round(src_w * scale)),
                                           max(1, round(src_h * scale))))
                preview_canvas = np.zeros((300, 400, 3), dtype=np.uint8)
                py = (300 - resized.shape[0]) // 2
                px = (400 - resized.shape[1]) // 2
                preview_canvas[py:py + resized.shape[0],
                               px:px + resized.shape[1]] = resized
                preview_rgb = cv2.cvtColor(preview_canvas, cv2.COLOR_BGR2RGB)
                preview = QtGui.QImage(preview_rgb.data, 400, 300, preview_rgb.strides[0],
                                       QtGui.QImage.Format_RGB888).copy()
                if not (self.scanning.is_set() and self.face_mode):
                    self.preview.emit(preview)
                if not self.scanning.is_set():
                    self.temporal.reset()
                    self.msleep(30)
                    continue
                version = self.version
                if version != last_version:
                    self.temporal.reset()
                    self.face_cropper.reset()
                    last_version = version
                width, height, stride, model_w, model_h = DETAILS[self.quality]
                scan_bgr, located = (self.face_cropper.crop(bgr, self.face_zoom)
                                     if self.face_mode else (bgr, False))
                if not self.face_mode:
                    # Use the native aspect ratio so HD capture does not widen faces.
                    native_h, native_w = scan_bgr.shape[:2]
                    height = max(180, int(round(width * native_h / native_w)))
                    model_h = max(224, int(round(model_w * height / width / 14.0)) * 14)
                rgb = cv2.cvtColor(cv2.resize(scan_bgr, (width, height)), cv2.COLOR_BGR2RGB)
                # Show the same framing that the 3D surface receives.
                if self.face_mode:
                    preview_rgb = cv2.resize(rgb, (400, 300))
                    preview = QtGui.QImage(preview_rgb.data, 400, 300,
                                           preview_rgb.strides[0], QtGui.QImage.Format_RGB888).copy()
                    self.preview.emit(preview)
                if estimator is None:
                    self.status.emit('Loading Depth Anything V2...')
                    estimator = DepthEstimator()
                pad = self.padding
                extended = cv2.copyMakeBorder(rgb, pad, pad, pad, pad,
                                               cv2.BORDER_REPLICATE) if pad else rgb
                parameters = inspect.signature(estimator.predict).parameters
                if 'model_width' in parameters:
                    depth_raw = estimator.predict(extended, model_width=model_w,
                                                  model_height=model_h)
                elif 'input_size' in parameters:
                    depth_raw = estimator.predict(extended, input_size=(model_h, model_w))
                else:
                    depth_raw = estimator.predict(extended)
                depth_raw = np.asarray(depth_raw, np.float32).squeeze()
                if depth_raw.ndim != 2:
                    raise ValueError('Depth model output was not 2D')
                if pad:
                    target = (width + 2 * pad, height + 2 * pad)
                    if depth_raw.shape != (target[1], target[0]):
                        depth_raw = cv2.resize(depth_raw, target, interpolation=cv2.INTER_LINEAR)
                    depth_raw = depth_raw[pad:pad + height, pad:pad + width]
                depth = normalized_depth(depth_raw, width, height, self.smooth, self.edge_guard)
                if version != self.version:
                    self.temporal.reset()
                    continue
                depth = self.temporal.apply(depth, rgb, self.stabilize)
                textured = portrait_texture(rgb, self.clarity,
                                            self.sharpness, self.color_denoise)
                patch = make_surface(textured, depth, stride, self.background,
                                     self.join, self.relief, self.perspective)
                if self.scanning.is_set() and version == self.version:
                    self.surface.emit(patch, version)
        except Exception as exc:
            self.scanning.clear()
            self.error.emit(f'{type(exc).__name__}: {exc}')
        finally:
            cap.release()

    def stop(self):
        self.scanning.clear()
        self.alive.clear()


class App(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Heges Lite v0.7 - Portrait Detail')
        self.resize(1320, 850)
        self.patch = None
        self.item = None
        self.first_frame = True
        self.setStyleSheet('''
            QWidget {background:#151b23; color:#e9eff7; font:12px Segoe UI;}
            QPushButton {background:#2a4763; border:0; border-radius:5px; padding:8px;}
            QPushButton:hover {background:#3b6587;}
            QComboBox {background:#2b394a; padding:7px;}
        ''')
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QHBoxLayout(root)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(420)
        scroll.setMaximumWidth(465)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        container = QtWidgets.QWidget()
        sidebar = QtWidgets.QVBoxLayout(container)
        scroll.setWidget(container)
        layout.addWidget(scroll)
        sidebar.addWidget(QtWidgets.QLabel('HEGES LITE - PORTRAIT DETAIL'))
        sidebar.addWidget(QtWidgets.QLabel('Newest frame only. A 2.5D estimate, not a full 3D scan.'))
        self.camera = QtWidgets.QLabel('Opening camera...')
        self.camera.setFixedSize(400, 300)
        self.camera.setAlignment(QtCore.Qt.AlignCenter)
        self.camera.setStyleSheet('background:#000;')
        sidebar.addWidget(self.camera)
        self.camera_info_label = QtWidgets.QLabel('Detecting camera resolution...')
        sidebar.addWidget(self.camera_info_label)
        buttons = QtWidgets.QHBoxLayout()
        self.start = QtWidgets.QPushButton('Start')
        self.freeze = QtWidgets.QPushButton('Freeze')
        self.clear = QtWidgets.QPushButton('Clear')
        self.front = QtWidgets.QPushButton('Front View')
        for b in (self.start, self.freeze, self.clear, self.front):
            buttons.addWidget(b)
        sidebar.addLayout(buttons)
        sidebar.addWidget(QtWidgets.QLabel('Preset'))
        self.presets = QtWidgets.QComboBox()
        self.presets.addItems(['Custom', 'Moving object (no ghost)', 'Still portrait (clean)', 'Ultra detail', 'Face Detail (recommended)'])
        sidebar.addWidget(self.presets)

        def combo(label, values, index):
            sidebar.addWidget(QtWidgets.QLabel(label))
            widget = QtWidgets.QComboBox()
            widget.addItems(values)
            widget.setCurrentIndex(index)
            sidebar.addWidget(widget)
            return widget

        def slider(label, lo, hi, value):
            lab = QtWidgets.QLabel(f'{label}: {value}')
            sidebar.addWidget(lab)
            bar = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            bar.setRange(lo, hi)
            bar.setValue(value)
            sidebar.addWidget(bar)
            bar.valueChanged.connect(lambda v: lab.setText(f'{label}: {v}'))
            return bar

        self.capture_quality = combo('Webcam capture (if supported)',
                                     ['640 x 480', '1280 x 720'], 0)
        self.face_mode = combo('Framing', ['Whole camera frame', 'Auto Face Focus'], 0)
        self.face_zoom = slider('Face focus zoom (%)', 0, 100, 55)
        self.clarity = slider('Face local contrast (%)', 0, 100, 55)
        self.sharpness = slider('Texture sharpness (%)', 0, 100, 35)
        self.color_denoise = slider('Camera noise removal (%)', 0, 100, 20)
        self.detail = combo('Detail', ['Fast', 'Balanced', 'Detailed', 'Ultra'], 2)
        self.smoothing = combo('Noise cleanup', ['Sharp', 'Balanced', 'Smooth'], 1)
        self.stability = combo('Motion stabilization',
                               ['OFF (no history)', 'Motion-safe', 'Still-only stronger'], 0)
        self.style = combo('Appearance',
                           ['Photo grayscale points', 'Color points', 'White points',
                            'Solid mesh', 'Wireframe', 'Color mesh'], 0)
        self.point_size = slider('Point size', 1, 6, 1)
        self.highlights = slider('Highlight ceiling (%)', 30, 100, 72)
        self.contrast = slider('Grayscale contrast (%)', 50, 200, 125)
        self.relief = slider('3D depth relief (%)', 0, 100, 40)
        self.perspective = slider('Perspective warp (%)', 0, 100, 0)
        self.border_pad = combo('AI border padding', ['Off', '16px', '32px', '48px'], 1)
        self.edge_guard = slider('Edge smoothing (px)', 0, 64, 28)
        self.continuity = slider('Connect mesh edges (%)', 0, 100, 90)
        self.background = slider('Remove distant background (%)', 0, 65, 0)
        exports = QtWidgets.QHBoxLayout()
        self.save_png = QtWidgets.QPushButton('Save PNG')
        self.save_obj = QtWidgets.QPushButton('Export OBJ')
        self.save_ply = QtWidgets.QPushButton('Export PLY')
        for b in (self.save_png, self.save_obj, self.save_ply):
            exports.addWidget(b)
        sidebar.addLayout(exports)
        settings_row = QtWidgets.QHBoxLayout()
        self.save_settings_button = QtWidgets.QPushButton('Save My Settings')
        self.load_settings_button = QtWidgets.QPushButton('Load My Settings')
        settings_row.addWidget(self.save_settings_button)
        settings_row.addWidget(self.load_settings_button)
        sidebar.addLayout(settings_row)
        self.status = QtWidgets.QLabel('Ready. For your face, choose Face Detail preset.')
        self.status.setWordWrap(True)
        sidebar.addWidget(self.status)
        sidebar.addStretch()

        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor((3, 5, 9))
        layout.addWidget(self.view, 1)
        self.reset_front()
        self.worker = Scanner()
        self.worker.preview.connect(lambda img: self.camera.setPixmap(QtGui.QPixmap.fromImage(img)))
        self.worker.camera_info.connect(self.camera_info_label.setText)
        self.worker.surface.connect(self.show_surface)
        self.worker.status.connect(self.status.setText)
        self.worker.error.connect(self.show_error)
        self.worker.start()

        self.start.clicked.connect(lambda: self.worker.scanning.set())
        self.freeze.clicked.connect(self.freeze_scan)
        self.clear.clicked.connect(self.clear_mesh)
        self.front.clicked.connect(self.reset_front)
        self.presets.currentIndexChanged.connect(self.set_preset)
        self.capture_quality.currentIndexChanged.connect(lambda v: self.update_worker('capture_quality', v))
        self.face_mode.currentIndexChanged.connect(lambda v: self.update_worker('face_mode', v))
        self.face_zoom.valueChanged.connect(lambda v: self.update_worker('face_zoom', v))
        self.clarity.valueChanged.connect(lambda v: self.update_worker('clarity', v))
        self.sharpness.valueChanged.connect(lambda v: self.update_worker('sharpness', v))
        self.color_denoise.valueChanged.connect(lambda v: self.update_worker('color_denoise', v))
        self.detail.currentIndexChanged.connect(lambda v: self.update_worker('quality', v))
        self.smoothing.currentIndexChanged.connect(lambda v: self.update_worker('smooth', v))
        self.stability.currentIndexChanged.connect(lambda v: self.update_worker('stabilize', v))
        self.border_pad.currentIndexChanged.connect(lambda v: self.update_worker('padding', [0, 16, 32, 48][v]))
        self.edge_guard.valueChanged.connect(lambda v: self.update_worker('edge_guard', v))
        self.relief.valueChanged.connect(lambda v: self.update_worker('relief', v))
        self.perspective.valueChanged.connect(lambda v: self.update_worker('perspective', v))
        self.continuity.valueChanged.connect(lambda v: self.update_worker('join', v))
        self.background.valueChanged.connect(lambda v: self.update_worker('background', v))
        self.style.currentIndexChanged.connect(self.draw)
        self.point_size.valueChanged.connect(self.draw)
        self.highlights.valueChanged.connect(self.draw)
        self.contrast.valueChanged.connect(self.draw)
        self.save_png.clicked.connect(self.export_png)
        self.save_obj.clicked.connect(self.export_obj)
        self.save_ply.clicked.connect(self.export_ply)
        self.save_settings_button.clicked.connect(self.save_settings)
        self.load_settings_button.clicked.connect(self.load_settings)
        # Restore only settings that were explicitly saved previously.
        if self.settings_file().exists():
            self.load_settings(quiet=True)

    @staticmethod
    def settings_file():
        return Path(__file__).with_name('heges_lite_v07_settings.json')

    def settings_controls(self):
        return {
            'detail': self.detail, 'capture_quality': self.capture_quality,
            'face_mode': self.face_mode, 'face_zoom': self.face_zoom,
            'clarity': self.clarity, 'sharpness': self.sharpness,
            'color_denoise': self.color_denoise, 'smoothing': self.smoothing,
            'stability': self.stability, 'style': self.style,
            'point_size': self.point_size, 'highlights': self.highlights,
            'contrast': self.contrast, 'relief': self.relief,
            'perspective': self.perspective, 'border_pad': self.border_pad,
            'edge_guard': self.edge_guard, 'continuity': self.continuity,
            'background': self.background,
        }

    def save_settings(self):
        data = {}
        for name, control in self.settings_controls().items():
            data[name] = (control.currentIndex() if isinstance(control, QtWidgets.QComboBox)
                          else control.value())
        try:
            self.settings_file().write_text(json.dumps(data, indent=2), encoding='utf-8')
            self.status.setText('Custom settings saved beside this script.')
        except OSError as exc:
            self.show_error(str(exc))

    def load_settings(self, quiet=False):
        try:
            data = json.loads(self.settings_file().read_text(encoding='utf-8'))
            for name, control in self.settings_controls().items():
                value = data.get(name)
                if not isinstance(value, int):
                    continue
                if isinstance(control, QtWidgets.QComboBox):
                    if 0 <= value < control.count():
                        control.setCurrentIndex(value)
                elif control.minimum() <= value <= control.maximum():
                    control.setValue(value)
            if not quiet:
                self.status.setText('Custom settings loaded.')
        except (ValueError, OSError, TypeError) as exc:
            if not quiet:
                self.show_error('Could not load settings: ' + str(exc))

    def update_worker(self, field, value):
        setattr(self.worker, field, value)
        self.worker.version += 1

    def set_preset(self, index):
        if index == 0:
            return
        # All the below controls are editable after choosing a preset.
        presets = {
            1: (2, 1, 0, 0, 40, 0, 1, 28, 90, 0, 72, 125),
            2: (3, 2, 2, 0, 45, 0, 2, 32, 94, 0, 70, 125),
            3: (3, 1, 0, 0, 55, 0, 1, 20, 90, 0, 80, 130),
            4: (3, 1, 0, 0, 45, 0, 2, 26, 86, 0, 78, 135),
        }
        q, s, stab, style, relief, persp, pad, guard, join, bg, hi, contrast = presets[index]
        if index == 4:
            for ctrl, val in [(self.face_mode, 1), (self.capture_quality, 1),
                              (self.face_zoom, 55), (self.clarity, 68),
                              (self.sharpness, 38), (self.color_denoise, 25)]:
                ctrl.setCurrentIndex(val) if isinstance(ctrl, QtWidgets.QComboBox) else ctrl.setValue(val)
        for control, val in [
            (self.detail, q), (self.smoothing, s), (self.stability, stab),
            (self.style, style), (self.relief, relief), (self.perspective, persp),
            (self.border_pad, pad), (self.edge_guard, guard), (self.continuity, join),
            (self.background, bg), (self.highlights, hi), (self.contrast, contrast),
        ]:
            control.setCurrentIndex(val) if isinstance(control, QtWidgets.QComboBox) else control.setValue(val)

    def show_surface(self, surface, version):
        if version != self.worker.version or not self.worker.scanning.is_set():
            return
        self.patch = surface
        self.draw()
        if self.first_frame and len(surface.xyz):
            self.reset_front()
            self.first_frame = False
        self.status.setText(f'LIVE: {len(surface.xyz):,} points / {len(surface.faces):,} triangles')

    def draw(self, *_):
        if self.item is not None:
            self.view.removeItem(self.item)
            self.item = None
        p = self.patch
        if p is None or len(p.xyz) == 0:
            return
        xyz = np.ascontiguousarray(world_to_view(p.xyz), np.float32)
        style = self.style.currentIndex()
        if style < 3:
            rgba = dot_colors(p.rgb, style, self.highlights.value(), self.contrast.value())
            self.item = gl.GLScatterPlotItem(pos=xyz, color=rgba,
                                             size=self.point_size.value(), pxMode=True)
            # Crucial: pyqtgraph's additive point rendering can display points
            # THROUGH nearer points, creating a see-through/doubled silhouette.
            # Opaque rendering enables proper depth testing instead.
            self.item.setGLOptions('opaque')
        elif len(p.faces):
            faces = np.ascontiguousarray(p.faces[:, [0, 2, 1]], np.int32)
            if style == 5:
                rgba = np.column_stack((p.rgb.astype(np.float32) / 255.0,
                                        np.ones(len(xyz), np.float32))).astype(np.float32)
                mesh = gl.MeshData(vertexes=xyz, faces=faces, vertexColors=rgba)
                self.item = gl.GLMeshItem(meshdata=mesh, drawEdges=False,
                                          shader='shaded', smooth=True, computeNormals=True)
            else:
                mesh = gl.MeshData(vertexes=xyz, faces=faces)
                self.item = gl.GLMeshItem(meshdata=mesh, drawEdges=(style == 4),
                                          drawFaces=(style != 4), edgeColor=(.9, .9, 1, 1),
                                          color=(.9, .93, .97, 1), shader='shaded',
                                          smooth=(style != 4), computeNormals=(style != 4))
        if self.item is not None:
            self.view.addItem(self.item)

    def reset_front(self):
        if self.patch is not None and len(self.patch.xyz):
            pos = world_to_view(self.patch.xyz)
            lo, hi = np.percentile(pos, (5, 95), axis=0)
            center = (lo + hi) / 2.0
            size = max(float(hi[0] - lo[0]), float(hi[2] - lo[2]))
            dist = float(np.clip(size * 1.85, 1.15, 6))
        else:
            center, dist = [0.0, 1.0, 0.0], 2.5
        self.view.setCameraPosition(pos=QtGui.QVector3D(*[float(v) for v in center]),
                                    distance=dist, elevation=0, azimuth=-90)

    def freeze_scan(self):
        self.worker.scanning.clear()
        self.worker.version += 1
        self.status.setText('Frozen; rotate or export the current surface.')

    def clear_mesh(self):
        self.worker.version += 1
        self.patch = None
        self.first_frame = True
        self.draw()
        self.status.setText('Cleared.')

    def show_error(self, msg):
        self.status.setText('ERROR: ' + msg)
        QtWidgets.QMessageBox.warning(self, 'Heges Lite', msg)

    def export_png(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save view', 'surface.png', 'PNG (*.png)')
        if path:
            self.view.grab().save(path)

    def export_obj(self):
        if self.patch is None or len(self.patch.xyz) == 0:
            self.status.setText('Nothing to export.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export OBJ mesh', 'surface.obj', 'OBJ (*.obj)')
        if not path:
            return
        xyz = world_to_view(self.patch.xyz)
        faces = self.patch.faces[:, [0, 2, 1]]
        with open(path, 'w', encoding='utf-8') as f:
            for pos, color in zip(xyz, self.patch.rgb):
                col = color.astype(np.float32) / 255.0
                f.write(f'v {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} {col[0]:.4f} {col[1]:.4f} {col[2]:.4f}\n')
            for a, b, c in faces:
                f.write(f'f {a+1} {b+1} {c+1}\n')
        self.status.setText('Exported OBJ: ' + path)

    def export_ply(self):
        if self.patch is None or len(self.patch.xyz) == 0:
            self.status.setText('Nothing to export.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export colored PLY', 'surface.ply', 'PLY (*.ply)')
        if not path:
            return
        xyz = world_to_view(self.patch.xyz)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('ply\nformat ascii 1.0\n')
            f.write(f'element vertex {len(xyz)}\n')
            f.write('property float x\nproperty float y\nproperty float z\n')
            f.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
            for pos, color in zip(xyz, self.patch.rgb):
                f.write(f'{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} {color[0]} {color[1]} {color[2]}\n')
        self.status.setText('Exported PLY: ' + path)

    def closeEvent(self, event):
        self.worker.stop()
        self.worker.wait()
        super().closeEvent(event)


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    window = App()
    window.show()
    sys.exit(app.exec())
