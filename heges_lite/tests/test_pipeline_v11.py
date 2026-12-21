"""Simulation of the async inference pipeline, no PySide6 or MediaPipe needed."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def load_worker_module():
    fake=types.ModuleType('PySide6')
    core=types.ModuleType('PySide6.QtCore')
    gui=types.ModuleType('PySide6.QtGui')
    widgets=types.ModuleType('PySide6.QtWidgets')
    core.QThread=type('QThread',(object,),{'__init__':lambda self:None})
    core.Signal=lambda *a:object()
    widgets.QWidget=type('QWidget',(object,),{})
    fake.QtCore=core;fake.QtGui=gui;fake.QtWidgets=widgets
    keys=('PySide6','PySide6.QtCore','PySide6.QtGui','PySide6.QtWidgets')
    previous={name:sys.modules.get(name) for name in keys}
    for name,obj in zip(keys,(fake,core,gui,widgets)):
        sys.modules[name]=obj
    try:
        spec=importlib.util.spec_from_file_location('finger_vfx_v11_test',ROOT/'finger_vfx.py')
        module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=module
        spec.loader.exec_module(module)
    finally:
        for name,obj in previous.items():
            if obj is None:
                sys.modules.pop(name,None)
            else:
                sys.modules[name]=obj
    return module


m=load_worker_module()


def fake_detection():
    xy=[(.30,.78)]*21
    xy[0]=(.30,.89);xy[9]=(.33,.43)
    xy[2]=(.21,.62);xy[3]=(.16,.54);xy[4]=(.10,.45)
    xy[5]=(.31,.47);xy[6]=(.31,.37);xy[8]=(.31,.19)
    return SimpleNamespace(hand_landmarks=[
        [SimpleNamespace(x=x,y=y) for x,y in xy]],
        handedness=[[SimpleNamespace(category_name='Left',score=.95)]])


class FakeMP:
    class ImageFormat:
        SRGB=1
    @staticmethod
    def Image(image_format,data):
        return data


class FakeLandmarker:
    def __init__(self,worker,automatic=True):
        self.worker=worker
        self.automatic=automatic
        self.sent=[]
    def detect_async(self,mpimage,timestamp):
        self.sent.append(timestamp)
        if self.automatic:
            self.worker._on_detection(fake_detection(),None,timestamp)


class PipelineTests(unittest.TestCase):
    def test_latest_frame_has_no_queue(self):
        cam=m.LatestCamera()
        cam.newest=(5,10.0,np.zeros((40,80,3),np.uint8))
        self.assertIsNone(cam.get_newer_than(5))
        self.assertEqual(cam.get_newer_than(4)[0],5)

    def test_one_pending_async_request(self):
        worker=m.FingerWorker(tracking_width=640,padding=0)
        hand=FakeLandmarker(worker,automatic=False)
        frame=np.zeros((90,160,3),np.uint8)
        worker._schedule_async(hand,FakeMP,frame,2.01,160/90,2.)
        worker._schedule_async(hand,FakeMP,frame,2.04,160/90,2.)
        self.assertEqual(len(hand.sent),1)
        self.assertIsNotNone(worker.pending)

    def test_callback_updates_filter_and_clears_pending(self):
        worker=m.FingerWorker(tracking_width=640,padding=0)
        hand=FakeLandmarker(worker)
        frame=np.zeros((90,160,3),np.uint8)
        worker._schedule_async(hand,FakeMP,frame,2.01,160/90,2.)
        self.assertIsNone(worker.pending)
        worker._consume_completed()
        pts,held,_=worker.engine.project(2.03)
        self.assertEqual(set(pts),{'left_thumb','left_index'})
        self.assertEqual(held,set())
        self.assertEqual(worker.callback_count,1)

    def test_old_callback_is_ignored(self):
        worker=m.FingerWorker(tracking_width=640,padding=0)
        hand=FakeLandmarker(worker,automatic=False)
        frame=np.zeros((90,160,3),np.uint8)
        worker._schedule_async(hand,FakeMP,frame,2.01,160/90,2.)
        worker._on_detection(fake_detection(),None,999)
        self.assertIsNotNone(worker.pending)
        self.assertIsNone(worker.completed)

    def test_auto_preprocessor_integration(self):
        worker=m.FingerWorker(tracking_width='auto',padding=.065)
        worker.inference_ema=60.
        hand=FakeLandmarker(worker,automatic=False)
        worker._schedule_async(hand,FakeMP,np.zeros((180,320,3),np.uint8),2.01,320/180,2.)
        self.assertEqual(worker.pending[2].inner_width,640)

    def test_extended_debug_renders_without_mutating_camera_frame(self):
        frame=np.full((160,320,3),55,np.uint8)
        out=m.FingerWorker._draw_extended_debug(frame,{'camera':'320x160','fps':30.,'hands':2})
        self.assertTrue(np.all(frame==55))
        self.assertEqual(out.shape,frame.shape)
        self.assertFalse(np.array_equal(out,frame))


if __name__=='__main__':
    unittest.main()
