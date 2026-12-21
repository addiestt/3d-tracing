"""CPU-only regression tests; no camera, Torch, GPU, PySide or Qt required."""
import importlib.util
from pathlib import Path
import sys
import types
import numpy as np
import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from heges_sculpt_v102 import MATERIALS, smooth_sculpt, subject_mask, material_color


def load_scanner_module():
    qt=types.ModuleType('PySide6')
    class Core:
        QThread=type('QThread',(),{})
        Signal=staticmethod(lambda *a: None)
    class Widgets:
        QMainWindow=type('QMainWindow',(),{})
    qt.QtCore=Core;qt.QtGui=types.SimpleNamespace();qt.QtWidgets=Widgets
    gl=types.ModuleType('pyqtgraph.opengl')
    pg=types.ModuleType('pyqtgraph');pg.opengl=gl
    saved={name:sys.modules.get(name) for name in ('PySide6','pyqtgraph','pyqtgraph.opengl')}
    try:
        sys.modules.update({'PySide6':qt,'pyqtgraph':pg,'pyqtgraph.opengl':gl})
        spec=importlib.util.spec_from_file_location('_heges_v102_test', ROOT/'live_surface_v102.py')
        m=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=m
        spec.loader.exec_module(m)
        return m
    finally:
        for n,v in saved.items():
            if v is None:sys.modules.pop(n,None)
            else:sys.modules[n]=v


def test_five_opaque_fixed_color_materials():
    assert len(MATERIALS)==5
    for i in range(5):
        c=material_color(i)
        assert len(c)==4 and c[3]==1
        assert all(0<=v<=1 for v in c)


def test_smoothing_removes_photographic_microstructure():
    h,w=160,200
    y,x=np.mgrid[:h,:w]
    coarse=.3+.52*np.exp(-((x-100)**2+(y-74)**2)/(20**2))
    checker=0.025*((-1)**(x+y))
    noisy=np.clip(coarse+checker,0,1).astype('float32')
    sm=smooth_sculpt(noisy,2,.2)
    assert np.std(sm-coarse)<0.016
    assert sm[74,100] > sm[0,0]+.35
    assert sm.dtype==np.float32


def test_sculpt_depth_does_not_modify_input():
    a=np.random.default_rng(23).uniform(.2,.9,(80,100)).astype('float32')
    b=a.copy()
    smooth_sculpt(a)
    np.testing.assert_array_equal(a,b)


def test_center_foreground_isolated():
    h,w=160,200
    y,x=np.ogrid[:h,:w]
    depth=np.ones((h,w),np.float32)*.22
    ellipse=((x-100)/55)**2+((y-83)/70)**2<1
    depth[ellipse]=.85
    mask=subject_mask(depth)
    assert mask[80,100]
    assert not mask[12,12]
    assert .18 < mask.mean() < .65


def test_reverse_depth_orientation_isolated():
    h,w=160,200
    y,x=np.ogrid[:h,:w]
    depth=np.ones((h,w),np.float32)*.80
    ellipse=((x-100)/55)**2+((y-83)/70)**2<1
    depth[ellipse]=.15
    mask=subject_mask(depth)
    assert mask[80,100] and not mask[12,12]


def test_ambiguous_depth_keeps_mesh_instead_of_disappearing():
    depth=np.ones((100,140),np.float32)*.52
    assert np.all(subject_mask(depth))


def test_cutout_removes_background_triangles():
    m=load_scanner_module()
    h,w=120,160
    y,x=np.ogrid[:h,:w]
    d=np.full((h,w),.2,np.float32)
    ellipse=((x-80)/45)**2+((y-62)/50)**2 < 1
    d[ellipse]=.88
    rgb=np.full((h,w,3),100,np.uint8)
    allmesh=m.make_surface(rgb,d,stride=4,mesh=True,relief=.8,join=.5,cutout=False)
    cut=m.make_surface(rgb,d,stride=4,mesh=True,relief=.8,join=.5,cutout=True)
    assert len(cut.faces)<len(allmesh.faces)*.80
    assert len(cut.faces)>0


def test_mesh_not_colored_by_webcam():
    m=load_scanner_module()
    rgb_a=np.zeros((60,80,3),np.uint8)
    rgb_b=np.full((60,80,3),255,np.uint8)
    depth=np.zeros((60,80),np.float32)+.4
    a=m.make_surface(rgb_a,depth,stride=4,mesh=True,relief=.8,join=.8)
    b=m.make_surface(rgb_b,depth,stride=4,mesh=True,relief=.8,join=.8)
    np.testing.assert_array_equal(a.xyz,b.xyz)
    np.testing.assert_array_equal(a.rgb,b.rgb)
    np.testing.assert_array_equal(a.faces,b.faces)
    assert np.all(a.lum==0)


def test_actual_gl_shader_has_no_vertex_colors():
    text=(ROOT/'live_surface_v102.py').read_text(encoding='utf-8')
    start=text.index('# FIRST-VERSION-STYLE PURE MATERIAL RENDERER.')
    end=text.index('\n    def reset_view(self):',start)
    block=text[start:end]
    assert "shader='shaded'" in block
    assert 'computeNormals=True' in block
    assert 'setColor(material_color(' in block
    assert 'self.mesh_item.setMeshData(vertexes=vertices,faces=faces)' in block
    assert 'setMeshData(vertexes=vertices,faces=faces,\n' not in block


def test_scanner_host_will_not_silently_fall_back():
    text=(ROOT/'scanner_host.py').read_text(encoding='utf-8')
    assert "else ('live_surface_v102.py',)" in text
    assert '--legacy' in text
