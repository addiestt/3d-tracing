"""Heges Lite - White Points Face Detail Edition"""

import inspect
import sys
import threading

import cv2
import numpy as np
import pyqtgraph.opengl as gl
from PySide6 import QtCore, QtGui, QtWidgets

from depth_model import DepthEstimator
from geometry import make_patch, world_to_view


# width, height, stride, AI width, AI height
DETAIL_LEVELS = [
    (320, 240, 6, 392, 294),   # Fast
    (480, 360, 4, 518, 392),   # Balanced
    (640, 480, 3, 686, 518),   # Detailed
    (640, 480, 2, 770, 574),   # Ultra
]


def preprocess_depth(depth, out_size, smoothing_mode):
    """Normalize and smooth depth while preserving edges."""
    out_w, out_h = out_size

    depth = np.asarray(depth, dtype=np.float32).squeeze()

    if depth.ndim != 2:
        raise ValueError("Depth model must return a 2D map.")

    if depth.shape != (out_h, out_w):
        depth = cv2.resize(depth, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    finite = np.isfinite(depth)
    if not finite.any():
        raise ValueError("Depth map contains no finite values.")

    fill = float(np.median(depth[finite]))
    depth = np.where(finite, depth, fill).astype(np.float32)

    lo, hi = np.percentile(depth, [2, 98])
    denom = max(hi - lo, 1e-6)
    depth = np.clip((depth - lo) / denom, 0.0, 1.0).astype(np.float32)

    if smoothing_mode == 0:  # Sharp
        return cv2.bilateralFilter(depth, 3, 0.03, 2)
    if smoothing_mode == 1:  # Natural
        return cv2.bilateralFilter(depth, 5, 0.06, 3)
    return cv2.bilateralFilter(depth, 7, 0.10, 4)  # Smooth


class CameraWorker(QtCore.QThread):
    preview = QtCore.Signal(object)
    mesh = QtCore.Signal(object, int)
    message = QtCore.Signal(str)
    failure = QtCore.Signal(str)

    def __init__(self):
        super().__init__()

        self.running = threading.Event()
        self.running.set()

        self.scanning = threading.Event()

        self.detail = 2
        self.smoothing = 1
        self.stabilization = 1

        self.cutoff = 0.0
        self.continuity = 0.22
        self.generation = 0

        self.prev_depth = None
        self.prev_gray = None

    def run(self):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(0, backend)

        if not cap.isOpened():
            self.failure.emit("Could not open webcam.")
            return

        estimator = None

        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            while self.running.is_set():
                ok, bgr = cap.read()

                if not ok:
                    self.msleep(40)
                    continue

                preview_rgb = cv2.cvtColor(
                    cv2.resize(bgr, (400, 300)),
                    cv2.COLOR_BGR2RGB
                )

                qimage = QtGui.QImage(
                    preview_rgb.data,
                    400,
                    300,
                    preview_rgb.strides[0],
                    QtGui.QImage.Format_RGB888
                ).copy()

                self.preview.emit(qimage)

                if not self.scanning.is_set():
                    self.msleep(20)
                    continue

                current_generation = self.generation

                width, height, stride, model_w, model_h = DETAIL_LEVELS[self.detail]

                resized_bgr = cv2.resize(bgr, (width, height))
                rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
                gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)

                if estimator is None:
                    self.message.emit("Loading depth model...")
                    estimator = DepthEstimator()
                    self.message.emit("Depth model ready.")

                params = inspect.signature(estimator.predict).parameters

                if "model_width" in params:
                    raw_depth = estimator.predict(
                        rgb,
                        model_width=model_w,
                        model_height=model_h
                    )
                elif "input_size" in params:
                    raw_depth = estimator.predict(
                        rgb,
                        input_size=(model_h, model_w)
                    )
                else:
                    raw_depth = estimator.predict(rgb)

                depth = preprocess_depth(raw_depth, (width, height), self.smoothing)

                # Motion-aware temporal stabilization
                if self.stabilization > 0 and self.prev_depth is not None and self.prev_gray is not None:
                    diff = cv2.absdiff(gray, self.prev_gray)
                    motion = float(np.mean(diff)) / 255.0

                    if self.stabilization == 1:  # Motion-safe
                        alpha = np.clip(0.75 - motion * 5.0, 0.0, 0.75)
                    else:  # Strong
                        alpha = np.clip(0.88 - motion * 6.0, 0.0, 0.88)

                    if alpha > 0.01 and self.prev_depth.shape == depth.shape:
                        depth = (alpha * self.prev_depth + (1.0 - alpha) * depth).astype(np.float32)

                self.prev_depth = depth.copy()
                self.prev_gray = gray.copy()

                patch = make_patch(
                    rgb,
                    depth,
                    stride=stride,
                    cutoff=self.cutoff,
                    discontinuity=self.continuity
                )

                if self.scanning.is_set() and current_generation == self.generation:
                    self.mesh.emit(patch, current_generation)

        except Exception as exc:
            self.scanning.clear()
            self.failure.emit(f"{type(exc).__name__}: {exc}")

        finally:
            cap.release()

    def stop(self):
        self.scanning.clear()
        self.running.clear()


class App(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Heges Lite - Artistic White Points")
        self.resize(1320, 820)

        self.current_patch = None
        self.item = None
        self.fit_on_next_frame = True

        self.setStyleSheet("""
            QWidget {
                background: #151b23;
                color: #edf2f7;
                font: 12px "Segoe UI";
            }
            QPushButton {
                background: #294762;
                border: 0;
                border-radius: 6px;
                padding: 8px;
            }
            QPushButton:hover {
                background: #386184;
            }
            QComboBox {
                background: #2b3847;
                padding: 6px;
            }
        """)

        root = QtWidgets.QWidget()
        self.setCentralWidget(root)

        main_row = QtWidgets.QHBoxLayout(root)
        left = QtWidgets.QVBoxLayout()
        main_row.addLayout(left, 0)

        title = QtWidgets.QLabel("HEGES LITE - ARTISTIC WHITE POINTS")
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        left.addWidget(title)

        subtitle = QtWidgets.QLabel("White point mode optimized to show facial detail more clearly.")
        subtitle.setWordWrap(True)
        left.addWidget(subtitle)

        self.webcam = QtWidgets.QLabel("Opening webcam...")
        self.webcam.setFixedSize(400, 300)
        self.webcam.setAlignment(QtCore.Qt.AlignCenter)
        self.webcam.setStyleSheet("background: black;")
        left.addWidget(self.webcam)

        top_buttons = QtWidgets.QHBoxLayout()
        self.start_btn = QtWidgets.QPushButton("Start")
        self.freeze_btn = QtWidgets.QPushButton("Freeze")
        self.clear_btn = QtWidgets.QPushButton("Clear")
        self.front_btn = QtWidgets.QPushButton("Front View")

        for button in (self.start_btn, self.freeze_btn, self.clear_btn, self.front_btn):
            top_buttons.addWidget(button)

        left.addLayout(top_buttons)

        # Detail level
        left.addWidget(QtWidgets.QLabel("Detail level"))
        self.detail_box = QtWidgets.QComboBox()
        self.detail_box.addItems(["Fast", "Balanced", "Detailed", "Ultra"])
        self.detail_box.setCurrentIndex(3)
        left.addWidget(self.detail_box)

        # Depth smoothing
        left.addWidget(QtWidgets.QLabel("Depth edge processing"))
        self.smooth_box = QtWidgets.QComboBox()
        self.smooth_box.addItems(["Sharp", "Natural", "Smooth"])
        self.smooth_box.setCurrentIndex(1)
        left.addWidget(self.smooth_box)

        # Temporal stabilization
        left.addWidget(QtWidgets.QLabel("Temporal stabilization"))
        self.temporal_box = QtWidgets.QComboBox()
        self.temporal_box.addItems(["Off", "Motion-safe", "Strong"])
        self.temporal_box.setCurrentIndex(1)
        left.addWidget(self.temporal_box)

        # Appearance
        left.addWidget(QtWidgets.QLabel("3D appearance"))
        self.style_box = QtWidgets.QComboBox()
        self.style_box.addItems([
            "Artistic white points",
            "White points (strong face)",
            "Grayscale points",
            "Solid mesh",
            "Wireframe",
            "Color mesh"
        ])
        self.style_box.setCurrentIndex(0)
        left.addWidget(self.style_box)

        # Point size
        self.point_size_label = QtWidgets.QLabel("Point size: 2")
        left.addWidget(self.point_size_label)
        self.point_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.point_slider.setRange(1, 6)
        self.point_slider.setValue(2)
        left.addWidget(self.point_slider)

        # White point contrast
        self.white_contrast_label = QtWidgets.QLabel("White point contrast: 70%")
        left.addWidget(self.white_contrast_label)
        self.white_contrast_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.white_contrast_slider.setRange(0, 100)
        self.white_contrast_slider.setValue(70)
        left.addWidget(self.white_contrast_slider)

        # Face emphasis
        self.face_emphasis_label = QtWidgets.QLabel("Face emphasis: 75%")
        left.addWidget(self.face_emphasis_label)
        self.face_emphasis_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.face_emphasis_slider.setRange(0, 100)
        self.face_emphasis_slider.setValue(75)
        left.addWidget(self.face_emphasis_slider)

        # Background suppression
        self.background_suppression_label = QtWidgets.QLabel("Background suppression: 35%")
        left.addWidget(self.background_suppression_label)
        self.background_suppression_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.background_suppression_slider.setRange(0, 100)
        self.background_suppression_slider.setValue(35)
        left.addWidget(self.background_suppression_slider)

        # Highlight ceiling
        self.highlight_ceiling_label = QtWidgets.QLabel("Highlight ceiling: 85%")
        left.addWidget(self.highlight_ceiling_label)
        self.highlight_ceiling_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.highlight_ceiling_slider.setRange(20, 100)
        self.highlight_ceiling_slider.setValue(85)
        left.addWidget(self.highlight_ceiling_slider)

        # Remove distant background
        self.cutoff_label = QtWidgets.QLabel("Remove distant background: 0%")
        left.addWidget(self.cutoff_label)
        self.cutoff_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.cutoff_slider.setRange(0, 65)
        self.cutoff_slider.setValue(0)
        left.addWidget(self.cutoff_slider)

        # Surface continuity
        self.continuity_label = QtWidgets.QLabel("Surface continuity: 85%")
        left.addWidget(self.continuity_label)
        self.continuity_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.continuity_slider.setRange(15, 100)
        self.continuity_slider.setValue(85)
        left.addWidget(self.continuity_slider)

        export_row = QtWidgets.QHBoxLayout()
        self.png_btn = QtWidgets.QPushButton("Save PNG")
        self.obj_btn = QtWidgets.QPushButton("Export OBJ")
        self.ply_btn = QtWidgets.QPushButton("Export PLY")

        for button in (self.png_btn, self.obj_btn, self.ply_btn):
            export_row.addWidget(button)

        left.addLayout(export_row)

        self.status = QtWidgets.QLabel("Ready.")
        self.status.setWordWrap(True)
        left.addWidget(self.status)
        left.addStretch()

        self.viewer = gl.GLViewWidget()
        self.viewer.setBackgroundColor((3, 5, 9))
        main_row.addWidget(self.viewer, 1)

        self.front_view()

        self.worker = CameraWorker()
        self.worker.preview.connect(self.set_preview)
        self.worker.mesh.connect(self.set_mesh)
        self.worker.message.connect(self.status.setText)
        self.worker.failure.connect(self.show_error)
        self.worker.start()

        self.start_btn.clicked.connect(self.start_scan)
        self.freeze_btn.clicked.connect(self.freeze)
        self.clear_btn.clicked.connect(self.clear)
        self.front_btn.clicked.connect(self.front_view)

        self.detail_box.currentIndexChanged.connect(self.set_detail)
        self.smooth_box.currentIndexChanged.connect(self.set_smoothing)
        self.temporal_box.currentIndexChanged.connect(self.set_temporal)
        self.style_box.currentIndexChanged.connect(self.draw)

        self.point_slider.valueChanged.connect(self.on_point_size_changed)
        self.white_contrast_slider.valueChanged.connect(self.on_slider_labels_changed)
        self.face_emphasis_slider.valueChanged.connect(self.on_slider_labels_changed)
        self.background_suppression_slider.valueChanged.connect(self.on_slider_labels_changed)
        self.highlight_ceiling_slider.valueChanged.connect(self.on_slider_labels_changed)
        self.cutoff_slider.valueChanged.connect(self.set_cutoff)
        self.continuity_slider.valueChanged.connect(self.set_continuity)

        self.png_btn.clicked.connect(self.save_png)
        self.obj_btn.clicked.connect(self.export_obj)
        self.ply_btn.clicked.connect(self.export_ply)

    def set_preview(self, image):
        self.webcam.setPixmap(QtGui.QPixmap.fromImage(image))

    def set_mesh(self, patch, generation):
        if generation != self.worker.generation:
            return

        if not self.worker.scanning.is_set():
            return

        self.current_patch = patch
        self.draw()

        if self.fit_on_next_frame and len(patch.xyz):
            self.front_view()
            self.fit_on_next_frame = False

        self.status.setText(
            f"LIVE - {len(patch.xyz):,} vertices / {len(patch.faces):,} triangles"
        )

    def artistic_white_colors(self, xyz, patch, strong=False):
        rgb = patch.rgb.astype(np.float32) / 255.0

        lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]

        highlight_ceiling = self.highlight_ceiling_slider.value() / 100.0
        highlight_ceiling = max(0.20, highlight_ceiling)

        lum = np.clip(lum, 0.0, highlight_ceiling) / highlight_ceiling

        shadow = 1.0 - lum

        contrast_amt = self.white_contrast_slider.value() / 100.0
        shadow = np.clip(shadow, 0.0, 1.0)
        shadow = shadow ** (1.25 - 0.75 * contrast_amt)

        # Foreground emphasis from original Z-depth
        depth = patch.xyz[:, 2].astype(np.float32)
        d_lo = np.percentile(depth, 5)
        d_hi = np.percentile(depth, 95)
        depth_norm = (depth - d_lo) / max(d_hi - d_lo, 1e-6)
        depth_norm = np.clip(depth_norm, 0.0, 1.0)
        foreground = 1.0 - depth_norm

        # Center / face emphasis
        x = xyz[:, 0]
        z = xyz[:, 2]

        cx = float(np.median(x))
        cz = float(np.median(z))

        sx = max(float(np.percentile(np.abs(x - cx), 85)), 1e-3)
        sz = max(float(np.percentile(np.abs(z - cz), 85)), 1e-3)

        radial = np.exp(-(((x - cx) / sx) ** 2 + ((z - cz) / sz) ** 2) * 1.4)
        face_emphasis = self.face_emphasis_slider.value() / 100.0

        background_suppression = self.background_suppression_slider.value() / 100.0
        bright_far = lum * (1.0 - foreground)

        if strong:
            alpha = (
                0.03
                + 0.80 * shadow
                + 0.12 * foreground
                + 0.22 * radial * face_emphasis
            )
        else:
            alpha = (
                0.05
                + 0.68 * shadow
                + 0.17 * foreground
                + 0.18 * radial * face_emphasis
            )

        alpha *= (1.0 - background_suppression * bright_far)
        alpha = np.clip(alpha, 0.02, 1.0)

        colors = np.ones((len(xyz), 4), dtype=np.float32)
        colors[:, 3] = alpha
        return colors

    def grayscale_point_colors(self, xyz, patch):
        rgb = patch.rgb.astype(np.float32) / 255.0
        lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        lum = np.clip(lum, 0.0, 1.0)

        contrast_amt = self.white_contrast_slider.value() / 100.0
        lum = np.clip((lum - 0.5) * (1.0 + contrast_amt * 1.8) + 0.5, 0.0, 1.0)

        colors = np.column_stack([lum, lum, lum, np.ones(len(lum), dtype=np.float32)]).astype(np.float32)
        return colors

    def draw(self, *_):
        if self.item is not None:
            self.viewer.removeItem(self.item)
            self.item = None

        patch = self.current_patch
        if patch is None or len(patch.xyz) == 0:
            return

        xyz = np.ascontiguousarray(world_to_view(patch.xyz), dtype=np.float32)

        mode = self.style_box.currentIndex()

        if mode in (0, 1, 2):
            if mode == 0:
                colors = self.artistic_white_colors(xyz, patch, strong=False)
            elif mode == 1:
                colors = self.artistic_white_colors(xyz, patch, strong=True)
            else:
                colors = self.grayscale_point_colors(xyz, patch)

            self.item = gl.GLScatterPlotItem(
                pos=xyz,
                color=colors,
                size=self.point_slider.value(),
                pxMode=True
            )

            try:
                self.item.setGLOptions("translucent")
            except Exception:
                pass

        elif len(patch.faces) > 0:
            faces = np.ascontiguousarray(patch.faces[:, [0, 2, 1]], dtype=np.int32)

            if mode == 5:  # Color mesh
                vertex_colors = np.column_stack((
                    patch.rgb.astype(np.float32) / 255.0,
                    np.ones(len(xyz), dtype=np.float32)
                )).astype(np.float32)

                mesh_data = gl.MeshData(
                    vertexes=xyz,
                    faces=faces,
                    vertexColors=vertex_colors
                )

                self.item = gl.GLMeshItem(
                    meshdata=mesh_data,
                    drawEdges=False,
                    smooth=True,
                    shader="shaded",
                    computeNormals=True
                )
            else:
                mesh_data = gl.MeshData(vertexes=xyz, faces=faces)

                self.item = gl.GLMeshItem(
                    meshdata=mesh_data,
                    drawEdges=(mode == 4),
                    drawFaces=(mode != 4),
                    edgeColor=(0.90, 0.92, 1.00, 1.00),
                    color=(0.95, 0.96, 1.00, 1.00),
                    smooth=(mode != 4),
                    shader="shaded",
                    computeNormals=(mode != 4)
                )

        if self.item is not None:
            self.viewer.addItem(self.item)

    def front_view(self):
        if self.current_patch is not None and len(self.current_patch.xyz):
            xyz = world_to_view(self.current_patch.xyz)

            low = np.percentile(xyz, 5, axis=0)
            high = np.percentile(xyz, 95, axis=0)

            center = (low + high) / 2.0
            view_size = max(float(high[0] - low[0]), float(high[2] - low[2]))
            distance = float(np.clip(view_size * 1.9, 1.3, 7.0))
        else:
            center = [0.0, 1.1, 0.0]
            distance = 2.6

        self.viewer.setCameraPosition(
            pos=QtGui.QVector3D(float(center[0]), float(center[1]), float(center[2])),
            distance=distance,
            elevation=0,
            azimuth=-90
        )

    def start_scan(self):
        self.worker.scanning.set()
        self.status.setText("Starting scan...")

    def freeze(self):
        self.worker.scanning.clear()
        self.worker.generation += 1
        self.status.setText("Frozen. Rotate or export.")

    def clear(self):
        self.worker.generation += 1
        self.current_patch = None
        self.fit_on_next_frame = True
        self.draw()
        self.status.setText("Cleared.")

    def set_detail(self, index):
        self.worker.detail = index
        self.worker.generation += 1

    def set_smoothing(self, index):
        self.worker.smoothing = index
        self.worker.generation += 1

    def set_temporal(self, index):
        self.worker.stabilization = index
        self.worker.prev_depth = None
        self.worker.prev_gray = None
        self.worker.generation += 1

    def on_point_size_changed(self, value):
        self.point_size_label.setText(f"Point size: {value}")
        self.draw()

    def on_slider_labels_changed(self):
        self.white_contrast_label.setText(
            f"White point contrast: {self.white_contrast_slider.value()}%"
        )
        self.face_emphasis_label.setText(
            f"Face emphasis: {self.face_emphasis_slider.value()}%"
        )
        self.background_suppression_label.setText(
            f"Background suppression: {self.background_suppression_slider.value()}%"
        )
        self.highlight_ceiling_label.setText(
            f"Highlight ceiling: {self.highlight_ceiling_slider.value()}%"
        )
        self.draw()

    def set_cutoff(self, value):
        self.worker.cutoff = value / 100.0
        self.cutoff_label.setText(f"Remove distant background: {value}%")
        self.worker.generation += 1

    def set_continuity(self, value):
        # 15..100 slider -> discontinuity about 0.12..0.45
        mapped = 0.12 + (value / 100.0) * 0.33
        self.worker.continuity = float(mapped)
        self.continuity_label.setText(f"Surface continuity: {value}%")
        self.worker.generation += 1

    def show_error(self, message):
        self.status.setText("ERROR: " + message)
        QtWidgets.QMessageBox.warning(self, "Heges Lite", message)

    def save_png(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save 3D view",
            "surface.png",
            "PNG (*.png)"
        )

        if path:
            self.viewer.grab().save(path)
            self.status.setText("Saved: " + path)

    def export_obj(self):
        patch = self.current_patch
        if patch is None or len(patch.xyz) == 0:
            self.status.setText("Start scanning before export.")
            return

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export OBJ",
            "surface.obj",
            "OBJ (*.obj)"
        )

        if not path:
            return

        points = world_to_view(patch.xyz)
        faces = patch.faces[:, [0, 2, 1]]

        with open(path, "w", encoding="utf-8") as f:
            for xyz, rgb in zip(points, patch.rgb):
                r, g, b = rgb.astype(np.float32) / 255.0
                f.write(
                    f"v {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} {r:.4f} {g:.4f} {b:.4f}\n"
                )

            for a, b, c in faces:
                f.write(f"f {a+1} {b+1} {c+1}\n")

        self.status.setText("OBJ saved: " + path)

    def export_ply(self):
        patch = self.current_patch
        if patch is None or len(patch.xyz) == 0:
            self.status.setText("Start scanning before export.")
            return

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export PLY",
            "surface.ply",
            "PLY (*.ply)"
        )

        if not path:
            return

        points = world_to_view(patch.xyz)

        with open(path, "w", encoding="utf-8") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")

            for xyz, rgb in zip(points, patch.rgb):
                f.write(
                    f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} "
                    f"{int(rgb[0])} {int(rgb[1])} {int(rgb[2])}\n"
                )

        self.status.setText("PLY saved: " + path)

    def closeEvent(self, event):
        self.worker.stop()
        self.worker.wait()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = App()
    window.show()
    sys.exit(app.exec())