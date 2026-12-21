"""Heges Lite v1.1: geometry helpers and optimized portal rendering.

This module deliberately does not depend on Qt, MediaPipe or the webcam. All
coordinates passed to the renderer are normalized to the *original* frame.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np

TIP_IDS = (4, 8)
POINT_NAMES = ('left_thumb', 'left_index', 'right_thumb', 'right_index')
BAYER4 = np.array([[0,8,2,10], [12,4,14,6], [3,11,1,9], [15,7,13,5]], np.float32) / 16


def _dist(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float32) - np.asarray(b, np.float32)))


def _angle(a, b, c):
    a, b, c = (np.asarray(p, np.float32) for p in (a,b,c))
    u, v = a-b, c-b
    norm = np.linalg.norm(u)*np.linalg.norm(v)
    return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/max(norm,1e-9),-1,1))))


@dataclass(frozen=True)
class DetectionTransform:
    """Transform landmarks from padded model-input space to camera space."""
    image_width: int
    image_height: int
    pad_x: int
    pad_y: int

    @property
    def inner_width(self):
        return self.image_width - 2*self.pad_x

    @property
    def inner_height(self):
        return self.image_height - 2*self.pad_y

    def to_camera(self, x, y):
        if self.inner_width <= 0 or self.inner_height <= 0:
            raise ValueError('Padding cannot consume the image')
        return ((float(x)*self.image_width-self.pad_x)/self.inner_width,
                (float(y)*self.image_height-self.pad_y)/self.inner_height)


def prepare_detection_image(bgr, tracking_width=768, border_ratio=.055):
    """RGB model image with neutral margins (not synthetic hand pixels).

    Padding shifts near-edge hands away from the model-input boundary. It cannot
    recreate fingers already outside the webcam image; coordinates are mapped
    back to the real camera image for the renderer.
    """
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError('Expected BGR camera image')
    if tracking_width < 320 or tracking_width > 1600:
        raise ValueError('tracking_width must be between 320 and 1600')
    if not 0 <= border_ratio <= .15:
        raise ValueError('border_ratio must be between 0 and 0.15')
    h,w = bgr.shape[:2]
    resized_h = max(1,int(round(tracking_width*h/w)))
    resized = cv2.resize(bgr,(tracking_width,resized_h),interpolation=cv2.INTER_AREA)
    px=int(round(tracking_width*border_ratio))
    py=int(round(resized_h*border_ratio))
    # Uniform, non-reflected border to avoid confusing duplicate fingertips.
    padded=cv2.copyMakeBorder(resized,py,py,px,px,cv2.BORDER_CONSTANT,value=(38,38,38))
    rgb=np.ascontiguousarray(cv2.cvtColor(padded,cv2.COLOR_BGR2RGB))
    return rgb, DetectionTransform(rgb.shape[1],rgb.shape[0],px,py)


def extended_tips(landmarks, aspect=16/9):
    """Find thumb/index tips with relaxed *but nonzero* pose gating.

    MediaPipe's landmarks give tip positions even when fingers are somewhat bent.
    A loosely extended test avoids accidentally turning a closed fist into a
    portal, without requiring perfectly straight fingers.
    """
    if len(landmarks)<21:
        return {}
    p=np.asarray([[float(lm.x)*aspect,float(lm.y)] for lm in landmarks],np.float32)
    if not np.all(np.isfinite(p)):
        return {}
    palm_size=max(_dist(p[0],p[9]),1e-6)
    index_reach=_dist(p[8],p[5]) > 1.07*max(_dist(p[6],p[5]),1e-6)
    index_bend=_angle(p[5],p[6],p[8]) >= 108
    thumb_sep=_dist(p[4],p[5]) > .34*palm_size
    thumb_bend=_angle(p[2],p[3],p[4]) >= 105
    tips={}
    for name,idx,valid in [('thumb',4,thumb_sep and thumb_bend),
                           ('index',8,index_reach and index_bend)]:
        if not valid:
            continue
        x,y=float(landmarks[idx].x),float(landmarks[idx].y)
        if -.025<=x<=1.025 and -.025<=y<=1.025:
            tips[name]=(float(np.clip(x,0,1)),float(np.clip(y,0,1)))
    return tips


class HandIdentity:
    """Keep the side labels attached to hands even during temporary score flips.

    MediaPipe handedness seeds an identity, then recent wrist trajectories have
    priority for continuity. State expires after a short gap. This cannot solve
    a full hand-on-hand occlusion or arbitrarily long crossing.
    """
    def __init__(self, hold_seconds=.42):
        self.previous={}
        self.last_seen={}
        self.hold_seconds=float(hold_seconds)

    def assign(self, hands, now=None):
        """hands: iterable of {'wrist': (x,y), 'label':..., 'score':...}."""
        now=time.monotonic() if now is None else float(now)
        self.previous={k:v for k,v in self.previous.items()
                       if now-self.last_seen.get(k,-1e9) <= self.hold_seconds}
        if not hands:
            return {}
        hands=list(hands[:2])
        sides=('left','right')
        if len(hands)==1:
            options=[(sides[0],),(sides[1],)]
        else:
            options=[('left','right'),('right','left')]

        def cost(mapping):
            value=0.0
            for hand,side in zip(hands,mapping):
                wrist=hand['wrist']
                if side in self.previous:
                    value += 2.6*_dist(wrist,self.previous[side])
                else:
                    # Weak first-contact prior; once tracked, wrist motion wins.
                    value += .11*((1-wrist[0]) if side=='right' else wrist[0])
                label=hand.get('label','')
                score=float(hand.get('score',0))
                if label in sides and score>=.50 and label!=side:
                    value += .19*min(score,1.0)
            return value

        mapping=min(options,key=cost)
        chosen={}
        for hand,side in zip(hands,mapping):
            chosen[side]=hand
            self.previous[side]=hand['wrist']
            self.last_seen[side]=now
        return chosen


def choose_points(result, aspect=16/9, identity=None, transform=None,
                  now=None, diagnostics=False):
    """Return camera-space named fingertip points from a MediaPipe result.

    diagnostics=True additionally returns a tiny summary for the F8 overlay.
    """
    hands=[]
    landmarks=getattr(result,'hand_landmarks',None) or []
    handedness=getattr(result,'handedness',None) or []
    for i,raw in enumerate(landmarks[:2]):
        if len(raw)<21:
            continue
        lm=[]
        for point in raw:
            x,y=(transform.to_camera(point.x,point.y)
                 if transform is not None else (float(point.x),float(point.y)))
            lm.append(SimpleNamespace(x=x,y=y))
        score,label=0.0,''
        if i<len(handedness) and handedness[i]:
            cat=handedness[i][0]
            score=float(getattr(cat,'score',0) or 0)
            label=str(getattr(cat,'category_name','')).lower()
        hands.append({'score':score,'label':label,
                      'wrist':(lm[0].x,lm[0].y),
                      'tips':extended_tips(lm,aspect)})
    if identity is None:
        identity=HandIdentity()
    selected=identity.assign(hands,now=now)
    points={f'{side}_{finger}':xy for side,hand in selected.items()
            for finger,xy in hand['tips'].items()}
    if diagnostics:
        info={'hands':len(hands),'tips':len(points),
              'left':','.join(sorted(selected.get('left',{}).get('tips',{}))) or '-',
              'right':','.join(sorted(selected.get('right',{}).get('tips',{}))) or '-'}
        return points,info
    return points


class SmoothTips:
    """Stable tips with a 120ms maximum disappearance hold, no trail frames."""
    def __init__(self, previous_weight=.35, jump_threshold=.13, hold_seconds=.12):
        self.previous={}
        self.seen_at={}
        self.held_keys=set()
        self.previous_weight=float(previous_weight)
        self.jump_threshold=float(jump_threshold)
        self.hold_seconds=float(hold_seconds)

    def update(self, points, now=None):
        now=time.monotonic() if now is None else float(now)
        next_points={}
        held=set()
        for name,p in points.items():
            if name not in POINT_NAMES:
                continue
            p=np.asarray(p,np.float32)
            if p.shape!=(2,) or not np.all(np.isfinite(p)):
                continue
            p=np.clip(p,0,1)
            old=self.previous.get(name)
            if old is not None and _dist(p,old)<self.jump_threshold:
                p=self.previous_weight*old+(1-self.previous_weight)*p
            next_points[name]=p
            self.seen_at[name]=now
        for name,p in self.previous.items():
            if name not in next_points and now-self.seen_at.get(name,-1e9) <= self.hold_seconds:
                next_points[name]=p.copy()
                held.add(name)
        self.previous=next_points
        self.held_keys=held
        self.seen_at={k:self.seen_at[k] for k in next_points}
        return {k:(float(p[0]),float(p[1])) for k,p in next_points.items()}


def valid_portal(points,width,height):
    """Four convex fingertip corners, with protection against collapsed shapes."""
    if len(points)!=4 or not all(k in points for k in POINT_NAMES):
        return None
    xy=np.array([points[k] for k in POINT_NAMES],np.float32)
    if not np.all(np.isfinite(xy)):
        return None
    xy[:,0]=np.clip(xy[:,0]*(width-1),0,width-1)
    xy[:,1]=np.clip(xy[:,1]*(height-1),0,height-1)
    hull=cv2.convexHull(xy).reshape(-1,2)
    if len(hull)!=4:
        return None
    if cv2.contourArea(hull)<max(500.0,width*height*.0015):
        return None
    if min(_dist(hull[i],hull[(i+1)%4]) for i in range(4))<10:
        return None
    return np.rint(hull).astype(np.int32)


def effect_halftone(frame):
    h,w=frame.shape[:2]
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    value=(255-gray).astype(np.float32)/255.0
    threshold=np.tile(BAYER4,(int(np.ceil(h/4)),int(np.ceil(w/4))))[:h,:w]
    mono=np.where(value>threshold,243,7).astype(np.uint8)
    return cv2.cvtColor(mono,cv2.COLOR_GRAY2BGR)


def render_effect(frame,points,portal_ready=True,held_keys=()):
    """Current frame only. Apply halftone within a tight portal ROI for speed.

    Using absolute Bayer coordinates preserves the original artistic pattern,
    even when the portal moves to a different position in the image.
    """
    img=frame.copy()
    h,w=img.shape[:2]
    pts=np.array([[int(np.clip(x,0,1)*(w-1)),int(np.clip(y,0,1)*(h-1))]
                  for x,y in points.values()],np.int32).reshape(-1,2)
    polygon=valid_portal(points,w,h) if portal_ready else None
    if polygon is not None:
        xmin=max(0,int(polygon[:,0].min())-2)
        ymin=max(0,int(polygon[:,1].min())-2)
        xmax=min(w,int(polygon[:,0].max())+3)
        ymax=min(h,int(polygon[:,1].max())+3)
        if xmax>xmin and ymax>ymin:
            roi=img[ymin:ymax,xmin:xmax]
            mask=np.zeros(roi.shape[:2],np.uint8)
            polygon_local=polygon-np.array([xmin,ymin],np.int32)
            cv2.fillConvexPoly(mask,polygon_local,255,lineType=cv2.LINE_AA)
            # Bayer4 threshold addresses use GLOBAL pixel positions, not the
            # cropped ROI origin. The output matches the old full-frame effect.
            gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
            inverted=(255-gray).astype(np.float32)/255.
            yy=(np.arange(ymin,ymax,dtype=np.int32)%4)[:,None]
            xx=(np.arange(xmin,xmax,dtype=np.int32)%4)[None,:]
            threshold=BAYER4[yy,xx]
            mono=np.where(inverted>threshold,243,7).astype(np.uint8)
            where=mask>0
            roi[where]=cv2.cvtColor(mono,cv2.COLOR_GRAY2BGR)[where]
        cv2.polylines(img,[polygon],True,(255,255,255),2,cv2.LINE_AA)
        cv2.polylines(img,[polygon],True,(200,210,225),1,cv2.LINE_AA)
    elif len(pts)>=2:
        hull=cv2.convexHull(pts).reshape(-1,2)
        if len(hull)>=2:
            cv2.polylines(img,[hull],len(hull)>=3,(245,245,245),2,cv2.LINE_AA)
    held_keys=set(held_keys)
    for name,(x,y) in points.items():
        pt=(int(np.clip(x,0,1)*(w-1)),int(np.clip(y,0,1)*(h-1)))
        faint=name in held_keys
        cv2.circle(img,pt,4 if faint else 5,(145,145,145) if faint else (255,255,255),-1,cv2.LINE_AA)
        cv2.circle(img,pt,8 if faint else 9,(125,125,125) if faint else (230,230,230),1,cv2.LINE_AA)
    return img,polygon is not None


def draw_diagnostics(frame,stats):
    """Hidden-by-default F8 troubleshooting overlay; no camera data is saved."""
    img=frame.copy()
    h,w=img.shape[:2]
    lines=[f'F8 DEBUG | camera {stats.get("camera","?")} | FPS {stats.get("fps",0):.1f}',
           f'MediaPipe hands: {stats.get("hands",0)} | finger tips: {stats.get("tips",0)} | held: {stats.get("held",0)}',
           f'Left {stats.get("left","-")} | Right {stats.get("right","-")}',
           f'Portal: {"ON" if stats.get("portal",False) else "OFF"} | inference {stats.get("inference_ms",0):.0f} ms',
           'F8 hide debug | Esc Home | F9 Scanner']
    panel_h=min(h,18+len(lines)*24)
    cv2.rectangle(img,(0,0),(min(w-1,570),panel_h),(8,13,19),-1)
    for i,line in enumerate(lines):
        y=25+i*23
        if y<h:
            cv2.putText(img,line,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.55,(239,243,246),1,cv2.LINE_AA)
    return img
