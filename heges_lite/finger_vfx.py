"""Heges Lite v1.1: non-blocking capture + MediaPipe fingertip VFX.

Launch: python finger_vfx.py [--demo] [--debug] [--sync]
Esc Home; F9 Scanner; F8 optional diagnostic overlay. No calibration or UI menus.
The webcam frame is never recorded or sent to a server.
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from finger_core import (draw_diagnostics, prepare_detection_image,
                         render_effect, valid_portal)
from finger_tracking_v11 import AdvancedFingerTracker, adaptive_tracking_width

MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/'
             'hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task')
MODEL_PATH = Path(__file__).with_name('models') / 'hand_landmarker.task'
EXIT_SCANNER = 24


def ensure_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 100_000:
        return MODEL_PATH
    tmp=MODEL_PATH.with_suffix('.task.download')
    try:
        with urllib.request.urlopen(MODEL_URL,timeout=35) as source, open(tmp,'wb') as out:
            while True:
                data=source.read(512*1024)
                if not data:
                    break
                out.write(data)
        if tmp.stat().st_size<100_000:
            raise RuntimeError('The downloaded model file appears incomplete')
        tmp.replace(MODEL_PATH)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError('Unable to acquire hand_landmarker.task: '+str(exc)) from exc
    return MODEL_PATH


class LatestCamera(threading.Thread):
    """Sole webcam owner. Latest frame wins; no capture or render backlog."""
    def __init__(self,camera_index=0):
        super().__init__(name='HegesCamera',daemon=True)
        self.index=camera_index
        self.alive=threading.Event()
        self.alive.set()
        self.lock=threading.Lock()
        self.newest=None    # (sequence, monotonic_time, BGR image)
        self.sequence=0
        self.ready=threading.Event()
        self.problem=None

    def run(self):
        cam=None
        try:
            backend=cv2.CAP_DSHOW if sys.platform=='win32' else cv2.CAP_ANY
            cam=cv2.VideoCapture(self.index, backend)
            if not cam.isOpened():
                raise RuntimeError('Webcam unavailable. Close other applications using the camera.')
            cam.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
            cam.set(cv2.CAP_PROP_BUFFERSIZE,1)
            self.ready.set()
            bad_frames=0
            while self.alive.is_set():
                ok,frame=cam.read()
                if not ok or frame is None:
                    bad_frames+=1
                    if bad_frames>40:
                        raise RuntimeError('Webcam stopped supplying frames')
                    time.sleep(.025)
                    continue
                bad_frames=0
                # The tracker sees the same mirrored orientation the user sees.
                frame=cv2.flip(frame,1)
                now=time.monotonic()
                with self.lock:
                    self.sequence+=1
                    self.newest=(self.sequence,now,frame)
        except Exception as exc:
            self.problem=str(exc)
        finally:
            self.ready.set()
            if cam is not None:
                cam.release()

    def get_newer_than(self,seq):
        with self.lock:
            value=self.newest
        return value if value is not None and value[0]!=seq else None

    def stop(self):
        self.alive.clear()


class FingerWorker(QtCore.QThread):
    frame_ready=QtCore.Signal(object)
    status=QtCore.Signal(str)
    failure=QtCore.Signal(str)

    def __init__(self,demo=False,tracking_width='auto',padding=.065,debug=False,
                 sync=False,camera_index=0,max_fps=32):
        super().__init__()
        self.alive=threading.Event()
        self.alive.set()
        self.ack=threading.Event()
        self.ack.set()
        self.demo=demo
        self.debug=debug
        self.tracking_width=tracking_width
        self.padding=padding
        self.sync=sync
        self.camera_index=camera_index
        self.max_fps=max_fps
        self.engine=AdvancedFingerTracker()
        self.lock=threading.Lock()
        self.pending=None       # (timestamp, camera_time, transform, frame_aspect, submit_time)
        self.completed=None     # (result, pending_metadata, completed_monotonic)
        self.last_submit_ms=-1
        self.inference_ema=0.
        self.callback_count=0

    def _on_detection(self,result,unused_output_image,timestamp_ms):
        # Runs on MediaPipe's callback thread. Keep work tiny and thread-safe.
        with self.lock:
            if self.pending and self.pending[0]==timestamp_ms:
                self.completed=(result,self.pending,time.monotonic())
                self.pending=None
                self.callback_count+=1

    def _show_frame(self,bgr):
        rgb=np.ascontiguousarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        h,w=rgb.shape[:2]
        qimg=QtGui.QImage(rgb.data,w,h,rgb.strides[0],QtGui.QImage.Format_RGB888).copy()
        self.ack.clear()
        self.frame_ready.emit(qimg)

    def _demo_frame(self,t):
        w,h=960,540
        yy,xx=np.mgrid[:h,:w]
        img=np.zeros((h,w,3),dtype=np.uint8)
        img[:,:,0]=(39+xx*67/w).astype(np.uint8)
        img[:,:,1]=(28+yy*65/h).astype(np.uint8)
        img[:,:,2]=42
        p={
            'left_thumb':(.22+.06*math.sin(t),.28+.035*math.cos(t)),
            'left_index':(.24+.05*math.sin(t+.5),.72+.035*math.cos(t)),
            'right_thumb':(.77+.055*math.sin(t+.6),.30+.035*math.cos(t)),
            'right_index':(.74+.06*math.sin(t+.2),.74+.04*math.cos(t+.6)),
        }
        # Reproduce intermittent lost landmarks in demo mode, too.
        if 5 < t%12 < 5.12:
            p.pop('left_index')
        cv2.putText(img,'v1.1 DEMO - NO CAMERA',(25,40),cv2.FONT_HERSHEY_SIMPLEX,.7,(170,170,170),2)
        return render_effect(img,p)[0]

    def _consume_completed(self):
        with self.lock:
            item=self.completed
            self.completed=None
        if item is None:
            return
        result,meta,finished=item
        _,image_time,transform,aspect,submitted=meta
        inference_ms=(finished-submitted)*1000
        self.inference_ema=(.82*self.inference_ema+.18*inference_ms
                            if self.inference_ema>0 else inference_ms)
        self.engine.observe(result,image_time,transform,aspect)

    def _schedule_async(self,landmarker,mp,frame,image_time,aspect,begin):
        with self.lock:
            busy=self.pending is not None
        if busy:
            return
        width=adaptive_tracking_width(self.tracking_width,self.inference_ema,
                                      self.engine.edge_hands,self.engine.large_hands)
        pad=max(self.padding,.09 if self.engine.edge_hands else self.padding)
        sample,transform=prepare_detection_image(frame,tracking_width=width,border_ratio=pad)
        mpimage=mp.Image(image_format=mp.ImageFormat.SRGB,data=sample)
        timestamp_ms=max(self.last_submit_ms+1,int((image_time-begin)*1000))
        self.last_submit_ms=timestamp_ms
        with self.lock:
            self.pending=(timestamp_ms,image_time,transform,aspect,time.monotonic())
        try:
            landmarker.detect_async(mpimage,timestamp_ms)
        except Exception:
            with self.lock:
                self.pending=None
            raise

    def run(self):
        cam=None
        model=None
        try:
            start=time.monotonic()
            if self.demo:
                next_show=0.
                while self.alive.is_set():
                    now=time.monotonic()
                    if self.ack.is_set() and now>=next_show:
                        frame=self._demo_frame(now-start)
                        if self.debug:
                            frame=draw_diagnostics(frame,{
                                'camera':'DEMO', 'fps':30.,'hands':2,'tips':4,'portal':True})
                        self._show_frame(frame)
                        next_show=now+1/30
                    else:
                        self.msleep(3)
                return
            self.status.emit('Loading MediaPipe hand model...')
            model_path=ensure_model()
            import mediapipe as mp
            runmode=(mp.tasks.vision.RunningMode.VIDEO if self.sync
                     else mp.tasks.vision.RunningMode.LIVE_STREAM)
            options=mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=runmode,
                num_hands=2,
                min_hand_detection_confidence=.50,
                min_hand_presence_confidence=.50,
                min_tracking_confidence=.50,
                **({'result_callback':self._on_detection} if not self.sync else {}),
            )
            model=mp.tasks.vision.HandLandmarker.create_from_options(options)
            cam=LatestCamera(self.camera_index)
            cam.start()
            while self.alive.is_set() and not cam.ready.wait(.05):
                pass
            if not self.alive.is_set():
                return
            if cam.problem:
                raise RuntimeError(cam.problem)
            mode='Async' if not self.sync else 'Sync fallback'
            self.status.emit(f'Finger tracker v1.1 ({mode}) | Esc Home | F9 Scanner | F8 Debug')
            last_seq=0
            next_show=0.
            smoothed_fps=0.
            previous_output_time=None
            stable_portal=0
            while self.alive.is_set():
                if cam.problem:
                    raise RuntimeError(cam.problem)
                self._consume_completed()
                if not self.ack.is_set() or time.monotonic()<next_show:
                    self.msleep(2)
                    continue
                latest=cam.get_newer_than(last_seq)
                if latest is None:
                    self.msleep(3)
                    continue
                last_seq,image_time,frame=latest
                h,w=frame.shape[:2]
                aspect=w/max(1,h)
                if self.sync:
                    width=adaptive_tracking_width(self.tracking_width,
                                    self.inference_ema,self.engine.edge_hands,self.engine.large_hands)
                    sample,tr=prepare_detection_image(frame,width,self.padding)
                    mpimg=mp.Image(image_format=mp.ImageFormat.SRGB,data=sample)
                    stamp=max(self.last_submit_ms+1,int((image_time-start)*1000))
                    self.last_submit_ms=stamp
                    t0=time.monotonic()
                    result=model.detect_for_video(mpimg,stamp)
                    elapsed=(time.monotonic()-t0)*1000
                    self.inference_ema=(.82*self.inference_ema+.18*elapsed
                                        if self.inference_ema else elapsed)
                    self.engine.observe(result,image_time,tr,aspect)
                else:
                    # Only one outstanding submission. Never queue old webcam frames.
                    self._schedule_async(model,mp,frame,image_time,aspect,start)
                    self._consume_completed()

                now=time.monotonic()
                points,held,ages=self.engine.project(now)
                dw=min(w,960)
                dh=max(1,int(round(h*dw/w)))
                render_frame=cv2.resize(frame,(dw,dh),interpolation=cv2.INTER_AREA)
                portal_possible=valid_portal(points,dw,dh) is not None
                stable_portal=stable_portal+1 if portal_possible else 0
                output,active=render_effect(render_frame,points,
                    portal_ready=stable_portal>=2,held_keys=held)
                if previous_output_time is not None:
                    dt=now-previous_output_time
                    if dt>0:
                        sample_fps=min(180.,1/dt)
                        smoothed_fps=(.84*smoothed_fps+.16*sample_fps
                                      if smoothed_fps else sample_fps)
                previous_output_time=now
                if self.debug:
                    stats=self.engine.stats(now)
                    stats.update({'fps':smoothed_fps,'camera':f'{w}x{h}',
                                  'held':len(held),'portal':active,
                                  'inference_ms':self.inference_ema,
                                  'mode':mode,'infer_count':self.callback_count,
                                  'input_lag_ms':max(0,(now-image_time)*1000)})
                    output=self._draw_extended_debug(output,stats)
                self._show_frame(output)
                next_show=time.monotonic()+1/self.max_fps
        except Exception as exc:
            message=f'{type(exc).__name__}: {exc}'
            self.failure.emit(message)
            print(message,file=sys.stderr,flush=True)
        finally:
            if cam is not None:
                cam.stop()
                cam.join(timeout=2.0)
            if model is not None:
                try: model.close()
                except Exception: pass

    @staticmethod
    def _draw_extended_debug(frame,stats):
        img=frame.copy()
        h,w=img.shape[:2]
        lines=[
            f'HEGES v1.1 | {stats.get("mode","?")} | Camera {stats.get("camera","?")} | display {stats.get("fps",0):.1f} FPS',
            f'Hands {stats.get("hands",0)} | accepted tips {stats.get("tips",0)} | held {stats.get("held",0)} | pose rejected {stats.get("gated",0)}',
            f'Inference {stats.get("inference_ms",0):.0f}ms | newest tracking age {stats.get("age_ms",0):.0f}ms | frame age {stats.get("input_lag_ms",0):.0f}ms',
            f'Outliers {stats.get("outliers",0)} | mismatched labels {stats.get("flips",0)} | portal {"ON" if stats.get("portal") else "OFF"}',
            'F8 diagnostics | Esc Home | F9 Scanner',
        ]
        panel_width=min(w-1,870)
        cv2.rectangle(img,(0,0),(panel_width,min(h-1,18+len(lines)*23)),(9,15,22),-1)
        for i,line in enumerate(lines):
            y=25+i*23
            if y<h:
                cv2.putText(img,line,(11,y),cv2.FONT_HERSHEY_SIMPLEX,.5,(238,244,250),1,cv2.LINE_AA)
        return img

    def stop(self):
        self.alive.clear()
        self.ack.set()


class FingerWindow(QtWidgets.QWidget):
    def __init__(self,demo=False,tracking_width='auto',padding=.065,debug=False,
                 sync=False,camera_index=0,max_fps=32):
        super().__init__()
        self.request_scanner=False
        self.setWindowTitle('Heges Lite v1.1 | Finger VFX')
        self.setStyleSheet('background:#05070d;color:#f5f8fc;')
        self.preview=QtWidgets.QLabel('Initializing Finger VFX...')
        self.preview.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.preview.setStyleSheet('background:#05070d;color:#e1e5eb;font-size:20px;')
        layout=QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.addWidget(self.preview)
        self.last_frame=None
        self.worker=FingerWorker(demo,tracking_width,padding,debug,sync,
                                 camera_index,max_fps)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.status.connect(self.on_status)
        self.worker.failure.connect(self.on_error)
        self.worker.start()
        for shortcut,callback in [('Esc',self.close),('F9',self.switch_to_scanner),
                                  ('F8',self.toggle_debug)]:
            key=QtGui.QShortcut(QtGui.QKeySequence(shortcut),self)
            key.activated.connect(callback)
            setattr(self,'shortcut_'+shortcut,key)
        self.showFullScreen()

    def toggle_debug(self):
        self.worker.debug=not self.worker.debug

    def switch_to_scanner(self):
        self.request_scanner=True
        self.close()

    def on_status(self,text):
        if self.last_frame is None:
            self.preview.setText(text)

    def on_error(self,text):
        self.preview.setText('TRACKER ERROR: '+text+'\n\nPress Esc to return Home.\nTry --sync if async fails.')
        print(text,file=sys.stderr,flush=True)

    def on_frame(self,frame):
        self.last_frame=QtGui.QPixmap.fromImage(frame)
        self.draw_frame()
        self.worker.ack.set()

    def draw_frame(self):
        if self.last_frame is None:
            return
        scaled=self.last_frame.scaled(self.preview.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation)
        self.preview.setPixmap(scaled)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.draw_frame()

    def keyPressEvent(self,event):
        if event.key()==QtCore.Qt.Key.Key_Escape:
            self.close()
        elif event.key()==QtCore.Qt.Key.Key_F9:
            self.switch_to_scanner()
        elif event.key()==QtCore.Qt.Key.Key_F8:
            self.toggle_debug()
        else:
            super().keyPressEvent(event)

    def closeEvent(self,event):
        self.worker.stop()
        if not self.worker.wait(100):
            event.ignore()
            QtCore.QTimer.singleShot(200,self.close)
            return
        super().closeEvent(event)


def main():
    parser=argparse.ArgumentParser(description='Heges Lite v1.1 -- Advanced Finger VFX')
    parser.add_argument('--demo',action='store_true',help='Render a portal with no camera or MediaPipe')
    parser.add_argument('--debug',action='store_true',help='Start with F8 diagnostics visible')
    parser.add_argument('--sync',action='store_true',help='Fall back to MediaPipe synchronous VIDEO mode')
    parser.add_argument('--tracking-width',default='auto',choices=['auto','640','768','960'],
                        help='Adaptive preprocessing or a fixed input width (default auto)')
    parser.add_argument('--padding',type=float,default=.065,
                        help='Detection image border padding from 0 to 0.15')
    parser.add_argument('--camera-index',type=int,default=0)
    parser.add_argument('--max-fps',type=int,default=32)
    args=parser.parse_args()
    if not 0<=args.padding<=.15:
        parser.error('--padding must be from 0 to 0.15')
    if not 10<=args.max_fps<=60:
        parser.error('--max-fps must be 10 to 60')
    width=(args.tracking_width if args.tracking_width=='auto'
           else int(args.tracking_width))
    app=QtWidgets.QApplication(sys.argv[:1])
    window=FingerWindow(demo=args.demo,tracking_width=width,padding=args.padding,
                        debug=args.debug,sync=args.sync,camera_index=args.camera_index,
                        max_fps=args.max_fps)
    result=app.exec()
    return EXIT_SCANNER if window.request_scanner else result


if __name__=='__main__':
    sys.exit(main())
