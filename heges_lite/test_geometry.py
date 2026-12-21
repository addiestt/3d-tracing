"""Run without Qt, transformers, webcam, or downloaded AI weights."""
import ast
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

source=Path(__file__).with_name('live_surface_v08.py').read_text(encoding='utf-8')
tree=ast.parse(source)
keep=[n for n in tree.body if (isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in
      ('Surface','make_surface','clean_depth','white_dot_mask')) or
      (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BAYER8' for t in n.targets))]
ns={'np':np,'cv2':cv2,'dataclass':dataclass,'__name__':'heges_test'}
exec(compile(ast.Module(body=keep,type_ignores=[]),'<geometry>', 'exec'),ns)

h,w=480,640
rgb=np.empty((h,w,3),np.uint8)
rgb[:]=[35,45,54]
# bright ellipse face and cheek with a hard edge close to image boundary
cv2.ellipse(rgb,(570,220),(85,160),0,0,360,(215,186,168),-1)
cv2.circle(rgb,(586,230),15,(12,12,12),-1)
d=np.linspace(0,1,w,dtype=np.float32)[None,:].repeat(h,axis=0)
d[:,w-54:]=0.92
# corners deliberately corrupted to mimic model edge noise
d[:8,:8]=np.nan
norm=ns['clean_depth'](d,w,h,1,16)
assert norm.shape==(h,w) and np.isfinite(norm).all()
point=ns['make_surface'](rgb,norm,stride=2,mesh=False,relief=.4,join=.7)
mesh=ns['make_surface'](rgb,norm,stride=5,mesh=True,relief=.4,join=.7)
assert len(point.xyz)>70000 and len(mesh.faces)>10000
assert np.any(point.u == w-1) and np.any(point.v == h-1)
assert not mesh.faces.size or np.max(mesh.faces)<len(mesh.xyz)
mask=ns['white_dot_mask'](point,contrast=66,edge_boost=38,background=24)
mask2=ns['white_dot_mask'](point,contrast=66,edge_boost=38,background=24)
assert mask.dtype==bool and np.array_equal(mask,mask2)
random1=ns['white_dot_mask'](point, contrast=66, edge_boost=38, background=24, pattern=1)
random2=ns['white_dot_mask'](point, contrast=66, edge_boost=38, background=24, pattern=1)
assert np.array_equal(random1,random2) and 0 < random1.sum() < len(random1)
assert 0 < mask.sum() < len(mask)
assert (np.ptp(point.xyz[:,0])>0.9) and (np.ptp(point.xyz[:,2])>0.6)
print(f'PASS: {len(point.xyz):,} points; {int(mask.sum()):,} visible pure-white dots; '
      f'{len(mesh.faces):,} solid triangles. Borders included, deterministic points.')
