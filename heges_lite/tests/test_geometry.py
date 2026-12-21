import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import make_patch, ScanSession, pseudo_depth


def test_patch_export(tmp_path):
    w,h=96,72
    rgb=np.zeros((h,w,3),np.uint8)
    rgb[:]=[100,150,190]
    U,V = np.meshgrid(np.arange(w),np.arange(h))
    depth=(2+np.exp(-((U-50)**2+(V-32)**2)/250.)*3).astype('float32')
    patch=make_patch(rgb,depth,stride=4,cutoff=.07)
    assert 0 < len(patch.faces) < 2*len(patch.xyz)
    assert patch.xyz.shape[1] == 3
    session=ScanSession()
    assert session.add_patch(patch,np.eye(3),np.zeros(3))
    ply=tmp_path/'test.ply'
    obj=tmp_path/'test.obj'
    assert session.export_ply(ply) > 0
    assert session.export_obj(obj)[1] > 0
    assert ply.read_bytes()[:3] == b'ply'
    assert '\nf ' in obj.read_text()


def test_depth_order():
    z, closeness = pseudo_depth(np.array([[0.,1.,2.,3.,4.,5.]],dtype='float32'))
    assert z[0,0]>z[0,-1]
    assert closeness[0,0]<closeness[0,-1]
