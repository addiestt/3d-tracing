"""Heges Lite: experimental RGB-webcam 3D scanning desktop application.

Run: python main.py
Demo: python main.py --demo

Not equivalent to a depth camera: AI generates arbitrary-scale depth and our RGB
visual odometry can drift or fail. The OBJ is a collection of surface patches,
not a fused watertight mesh.
"""
from __future__ import annotations

import argparse
import sys
import time
import threading
from pathlib import Path

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph.opengl as gl

from geometry import ScanSession, make_patch, world_to_view
from tracking import RoughPoseTracker
from depth_model import DepthEstimator


class CameraWorker(QtCore.QThread):
    preview = QtCore.Signal(object)
    geometry = QtCore.Signal(object)
    message = QtCore.Signal(str)
    failure = QtCore.Signal(str)

    def __init__(self, device: int = 0):
        super().__init__()
        self.camera_index = device
        self.active = threading.Event()
        self.active.set()
        self.scanning = threading.Event()
        self.reset_requested = threading.Event()
        self.model = None
        self.cutoff = 0.23
        self.stride = 6

    def run(self):
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW if sys.platform=='win32' else cv2.CAP_ANY)
        if not cap.isOpened():
            self.failure.emit('Camera unavailable. Close other apps using the webcam and check Windows camera permissions.')
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        tracker = RoughPoseTracker()
        last_added = 0.0
        try:
            self.message.emit('Camera ready. Click Start Scan.')
            while self.active.is_set():
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    time.sleep(0.12)
                    continue
                rgb = cv2.cvtColor(cv2.resize(bgr,(320,240),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                h,w = rgb.shape[:2]
                frame = QtGui.QImage(rgb.data,w,h,3*w,QtGui.QImage.Format_RGB888).copy()
                self.preview.emit(frame)
                if self.reset_requested.is_set():
                    tracker.reset()
                    last_added = 0.0
                    self.reset_requested.clear()
                if not self.scanning.is_set():
                    self.msleep(40)
                    continue
                try:
                    if self.model is None:
                        self.message.emit('Loading Depth Anything V2 Small (first use downloads model weights)...')
                        self.model = DepthEstimator()
                        self.message.emit('AI depth model loaded. Keep the target stationary and move the webcam slowly.')
                    depth = self.model.predict(rgb)
                    pose = tracker.track(rgb,depth)
                    if pose.success and pose.changed and time.monotonic()-last_added > .65:
                        patch = make_patch(rgb,depth,stride=self.stride,cutoff=self.cutoff)
                        if len(patch.xyz) > 50:
                            self.geometry.emit({'patch':patch,'R':pose.R.copy(),'t':pose.t.copy(),
                                                'status':pose.message})
                            tracker.mark_saved()
                            last_added = time.monotonic()
                    elif not pose.success:
                        self.message.emit(pose.message)
                except Exception as exc:
                    self.scanning.clear()
                    self.failure.emit(f'Processing stopped: {type(exc).__name__}: {exc}')
        finally:
            cap.release()

    def stop(self):
        self.scanning.clear()
        self.active.clear()


class HegesLite(QtWidgets.QMainWindow):
    def __init__(self, camera_index: int = 0, demo: bool = False):
        super().__init__()
        self.setWindowTitle('Heges Lite — Experimental RGB 3D Scanner')
        self.resize(1250,750)
        self.session = ScanSession(voxel_size=.027,max_patches=40,max_points=85_000)
        self.worker = None
        self.mesh_item = None
        self.point_item = None
        self.demo = demo
        self._make_ui()
        if demo:
            self._load_demo()
            self.set_message('DEMO MODE: synthetic test surface, not a real camera scan.')
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(False)
        else:
            self.worker = CameraWorker(camera_index)
            self.worker.preview.connect(self.on_preview)
            self.worker.geometry.connect(self.on_geometry)
            self.worker.message.connect(self.set_message)
            self.worker.failure.connect(self.show_failure)
            self.worker.start()

    def _make_ui(self):
        self.setStyleSheet('''
            QMainWindow, QWidget {background-color:#10151d; color:#e8edf5; font-family:Segoe UI; font-size:12px;}
            QPushButton {background-color:#26364a; border:1px solid #42566a; border-radius:7px; padding:9px 12px; font-weight:600;}
            QPushButton:hover {background-color:#344961;}
            QPushButton:disabled {color:#8994a2; background-color:#1d2632;}
            QLabel#heading {font-size:24px; font-weight:bold; color:#f4f7fa;}
            QLabel#hint {color:#a9b7c8;}
            QComboBox {background-color:#223041; padding:7px; border-radius:5px;}
            QSlider::groove:horizontal {background:#31475b; height:5px;}
            QSlider::handle:horizontal {background:#8bc7e6; width:14px; margin:-5px 0; border-radius:7px;}
        ''')
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(14,14,14,14)
        layout.setSpacing(15)
        left = QtWidgets.QWidget()
        left.setFixedWidth(420)
        l = QtWidgets.QVBoxLayout(left)
        l.setSpacing(11)
        heading = QtWidgets.QLabel('HEGES LITE')
        heading.setObjectName('heading')
        l.addWidget(heading)
        subtitle = QtWidgets.QLabel('Experimental webcam reconstruction • Python 3.12')
        subtitle.setObjectName('hint')
        l.addWidget(subtitle)
        self.preview_label = QtWidgets.QLabel('Waiting for webcam...')
        self.preview_label.setFixedHeight(285)
        self.preview_label.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_label.setStyleSheet('background:#020507; border:1px solid #3a4756; border-radius:9px;')
        l.addWidget(self.preview_label)
        btns = QtWidgets.QHBoxLayout()
        self.start_btn = QtWidgets.QPushButton('Start Scan')
        self.stop_btn = QtWidgets.QPushButton('Stop')
        self.reset_btn = QtWidgets.QPushButton('Clear Scan')
        self.stop_btn.setEnabled(False)
        btns.addWidget(self.start_btn)
        btns.addWidget(self.stop_btn)
        btns.addWidget(self.reset_btn)
        l.addLayout(btns)
        self.start_btn.clicked.connect(self.start_scan)
        self.stop_btn.clicked.connect(self.stop_scan)
        self.reset_btn.clicked.connect(self.clear_scan)
        form = QtWidgets.QFormLayout()
        form.setSpacing(9)
        self.style_box = QtWidgets.QComboBox()
        self.style_box.addItems(['White point cloud','Color point cloud','Triangle mesh','Mesh wireframe'])
        self.style_box.currentIndexChanged.connect(self.refresh_3d)
        form.addRow('3D view',self.style_box)
        self.cutoff_label = QtWidgets.QLabel('23%')
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(65)
        slider.setValue(23)
        slider.valueChanged.connect(self.set_cutoff)
        sl = QtWidgets.QHBoxLayout()
        sl.addWidget(slider)
        sl.addWidget(self.cutoff_label)
        form.addRow('Remove far surfaces',sl)
        l.addLayout(form)
        save = QtWidgets.QHBoxLayout()
        self.ply_btn = QtWidgets.QPushButton('Export points (.ply)')
        self.obj_btn = QtWidgets.QPushButton('Export mesh (.obj)')
        save.addWidget(self.ply_btn)
        save.addWidget(self.obj_btn)
        l.addLayout(save)
        self.ply_btn.clicked.connect(self.export_ply)
        self.obj_btn.clicked.connect(self.export_obj)
        self.info = QtWidgets.QLabel('Scanned frames: 0/40   •   Points: 0')
        self.info.setObjectName('hint')
        l.addWidget(self.info)
        self.status = QtWidgets.QLabel('Initializing...')
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(55)
        self.status.setStyleSheet('background:#1c2938; padding:10px; border-radius:7px; color:#b6d9ea;')
        l.addWidget(self.status)
        caveat = QtWidgets.QLabel('Experimental: requires a stationary object, moving camera, good light and textured surfaces. AI depth is NOT measured depth. Mesh may overlap or drift.')
        caveat.setObjectName('hint')
        caveat.setWordWrap(True)
        l.addWidget(caveat)
        l.addStretch(1)
        layout.addWidget(left)
        right = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel('Accumulated 3D surface')
        title.setStyleSheet('font-size:17px;font-weight:bold;')
        right.addWidget(title)
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor('#05090e')
        self.view.setCameraPosition(distance=4.6,elevation=18,azimuth=35)
        right.addWidget(self.view,1)
        help_text = QtWidgets.QLabel('Mouse drag: orbit  •  Wheel: zoom  •  Right drag: pan  •  Exported models use arbitrary units')
        help_text.setObjectName('hint')
        right.addWidget(help_text)
        layout.addLayout(right,1)

    @QtCore.Slot(object)
    def on_preview(self, frame):
        self.preview_label.setPixmap(QtGui.QPixmap.fromImage(frame).scaled(
            self.preview_label.size(),QtCore.Qt.KeepAspectRatio,QtCore.Qt.SmoothTransformation))

    @QtCore.Slot(object)
    def on_geometry(self, result):
        if not self.session.add_patch(result['patch'],result['R'],result['t']):
            self.stop_scan()
            self.set_message('Scan limit reached. Export the model or clear and start a new scan.')
            return
        self.info.setText(f'Scanned frames: {self.session.count}/{self.session.max_patches}   •   Points: {len(self.session.voxels):,}')
        self.set_message(f"{result['status']}. New surface added ({self.session.count}/{self.session.max_patches}).")
        self.refresh_3d()

    def set_message(self, message):
        self.status.setText(message)

    def show_failure(self, message):
        self.set_message(message)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        QtWidgets.QMessageBox.warning(self, 'Scanner issue', message)

    def start_scan(self):
        if self.worker is None:
            return
        self.worker.scanning.set()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.set_message('Starting depth estimation and tracking. First launch needs internet for model download.')

    def stop_scan(self):
        if self.worker is None:
            return
        self.worker.scanning.clear()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.set_message('Scan paused. Export or clear the scan. Keep the camera in place before resuming.')

    def clear_scan(self):
        self.session.clear()
        if self.worker is not None:
            self.worker.reset_requested.set()
        self.info.setText('Scanned frames: 0/40   •   Points: 0')
        if self.point_item is not None:
            self.view.removeItem(self.point_item)
            self.point_item = None
        if self.mesh_item is not None:
            self.view.removeItem(self.mesh_item)
            self.mesh_item = None
        self.set_message('Scan cleared. Ready.')

    def set_cutoff(self,value):
        self.cutoff_label.setText(f'{value}%')
        if self.worker is not None:
            self.worker.cutoff = value/100.0

    def refresh_3d(self):
        if self.point_item is not None:
            self.view.removeItem(self.point_item)
            self.point_item = None
        if self.mesh_item is not None:
            self.view.removeItem(self.mesh_item)
            self.mesh_item = None
        if self.session.count == 0:
            return
        style = self.style_box.currentIndex()
        if style < 2:
            xyz, rgb = self.session.preview_points()
            xyz = world_to_view(xyz)
            if len(xyz)==0:
                return
            if style == 0:
                rgba=np.ones((len(xyz),4),dtype=np.float32)
                rgba[:,:3] = .91
            else:
                rgba=np.column_stack((rgb.astype(np.float32)/255.0,
                                      np.ones(len(rgb),dtype=np.float32)))
            self.point_item = gl.GLScatterPlotItem(pos=xyz,color=rgba,size=2.0,pxMode=True)
            self.view.addItem(self.point_item)
        else:
            vertices, _, triangles = self.session.combined_mesh()
            if len(vertices) == 0 or len(triangles) == 0:
                return
            self.mesh_item=gl.GLMeshItem(vertexes=world_to_view(vertices),faces=triangles,
                drawEdges=(style == 3),drawFaces=(style==2),
                edgeColor=(.72,.87,1.0,.85), color=(.83,.88,.94,1),
                smooth=False,shader='shaded',glOptions='opaque')
            self.view.addItem(self.mesh_item)

    def _save_path(self,ext):
        dest,_=QtWidgets.QFileDialog.getSaveFileName(self, f'Export {ext.upper()}',
                              str(Path.home()/f'heges_lite_scan.{ext}'),f'{ext.upper()} files (*.{ext})')
        return dest

    def export_ply(self):
        dest=self._save_path('ply')
        if dest:
            try:
                n=self.session.export_ply(dest)
                self.set_message(f'Exported {n:,} point-cloud vertices to {dest}')
            except Exception as e:
                self.show_failure(str(e))

    def export_obj(self):
        dest=self._save_path('obj')
        if dest:
            try:
                nv,nf=self.session.export_obj(dest)
                self.set_message(f'Exported {nv:,} vertices and {nf:,} triangles to {dest} (unfused patches).')
            except Exception as e:
                self.show_failure(str(e))

    def _load_demo(self):
        # Synthetic depth and imagery. Helps users verify GL/exports without a camera/model.
        h,w=240,320
        U,V=np.meshgrid(np.arange(w),np.arange(h))
        g=np.exp(-((U-w/2)**2/(2*55**2)+(V-h/2)**2/(2*80**2)))
        nose=np.exp(-((U-w/2)**2/(2*13**2)+(V-h/2-8)**2/(2*25**2)))
        depth=(.8+1.8*g+1.4*nose).astype(np.float32)
        color=np.stack((np.clip(30+U*.5,0,255),
                        np.clip(60+V*.6,0,255),np.full_like(U,200)),axis=-1).astype(np.uint8)
        patch=make_patch(color,depth,stride=5,cutoff=.23)
        self.session.add_patch(patch,np.eye(3),np.zeros(3))
        self.info.setText(f'Synthetic test mesh: {len(self.session.voxels):,} points')
        self.refresh_3d()

    def closeEvent(self,event):
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait()  # Wait for camera and inference to cleanly exit.
        super().closeEvent(event)


def main():
    p=argparse.ArgumentParser(description='Heges Lite: experimental live RGB reconstruction')
    p.add_argument('--demo',action='store_true',help='No camera or AI needed: show a synthetic mesh')
    p.add_argument('--camera',type=int,default=0,help='OpenCV webcam index (default 0)')
    args=p.parse_args()
    app=QtWidgets.QApplication(sys.argv[:1])
    win=HegesLite(camera_index=args.camera,demo=args.demo)
    win.show()
    sys.exit(app.exec())

if __name__=='__main__':
    main()
