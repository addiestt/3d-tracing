"""Heges Lite 1.1 -- deterministic, camera-independent hand tracking engine.

MediaPipe supplies hand landmarks. This module owns identity, pose hysteresis,
One Euro filtering, bounded prediction and diagnostics. It never stores images.
Timestamps are monotonic seconds, preferably sampled at camera exposure/read.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict

import numpy as np

from finger_core import POINT_NAMES, _angle, _dist


@dataclass
class TrackerSettings:
    max_coast_seconds: float = 0.145
    min_cutoff: float = 1.55
    speed_beta: float = 0.30
    derivative_cutoff: float = 1.25
    outlier_base: float = 0.125
    outlier_speed: float = 3.9
    max_prediction_seconds: float = 0.075
    identity_memory_seconds: float = 0.55


def _safe_xy(point):
    p = np.asarray(point, np.float64)
    if p.shape != (2,) or not np.all(np.isfinite(p)):
        return None
    if np.any(p < -0.15) or np.any(p > 1.15):
        return None
    return p


def _alpha(dt, cutoff):
    return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * max(cutoff, 1e-4) * dt))


class OneEuro2D:
    """Time-aware low-pass: smooth at rest, less lag during rapid movement."""
    def __init__(self, settings: TrackerSettings):
        self.s = settings
        self.value = None
        self.derivative = np.zeros(2, np.float64)
        self.time = None

    def update(self, xy, now):
        point = np.asarray(xy, dtype=np.float64)
        now = float(now)
        if self.value is None or self.time is None or now - self.time > 0.6:
            self.value = point.copy()
            self.derivative[:] = 0
            self.time = now
            return self.value.copy()
        dt = max(1e-3, min(0.2, now-self.time))
        raw_derivative = (point-self.value)/dt
        ad = _alpha(dt, self.s.derivative_cutoff)
        self.derivative = ad*raw_derivative+(1-ad)*self.derivative
        speed = float(np.linalg.norm(self.derivative))
        cutoff = self.s.min_cutoff+self.s.speed_beta*speed
        a = _alpha(dt, cutoff)
        self.value = a*point+(1-a)*self.value
        self.time = now
        return self.value.copy()


@dataclass
class HandCandidate:
    wrist: tuple[float,float]
    center: tuple[float,float]
    scale: float
    label: str
    confidence: float
    landmarks: object = None


class PersistentHands:
    """Tracks two physical hand slots through order flips and short crossings.

    Assignment combines predicted wrist/center, scale, and weak handedness priors.
    True identity is unknowable under sufficiently long complete occlusion.
    """
    def __init__(self, memory_seconds=0.55):
        self.memory_seconds = memory_seconds
        self.tracks = {}
        self.flips_prevented = 0

    def _fresh(self, side, t):
        row = self.tracks.get(side)
        return row if row and t-row['time'] <= self.memory_seconds else None

    def _cost(self, hand, side, t):
        row = self._fresh(side,t)
        wrist = np.asarray(hand.wrist,np.float64)
        center = np.asarray(hand.center,np.float64)
        if row:
            dt = max(0, min(.18, t-row['time']))
            predicted = row['wrist'] + row['velocity']*dt
            predicted_center = row['center'] + row['velocity']*dt
            cost = 1.65*_dist(wrist,predicted)+.5*_dist(center,predicted_center)
            cost += 0.10*abs(math.log(max(hand.scale,1e-3)/max(row['scale'],1e-3)))
            # Classification can flip near crossing; continuity wins.
            if hand.label in ('left','right') and hand.label != side:
                cost += .07*hand.confidence
        else:
            cost = .09*(hand.center[0] if side=='left' else 1.0-hand.center[0])
            if hand.label in ('left','right') and hand.label!=side:
                cost += .16*hand.confidence
        return cost

    def assign(self, candidates, t):
        t = float(t)
        self.tracks = {side:row for side,row in self.tracks.items()
                       if t-row['time'] <= self.memory_seconds}
        candidates = list(candidates)[:2]
        if not candidates:
            return {}
        options = itertools.permutations(('left','right'),len(candidates))
        labels = min(options, key=lambda slots: sum(
            self._cost(candidate,side,t) for candidate,side in zip(candidates,slots)))
        output = {}
        for candidate, side in zip(candidates,labels):
            past=self._fresh(side,t)
            wrist=np.asarray(candidate.wrist,np.float64)
            center=np.asarray(candidate.center,np.float64)
            if past:
                dt=max(1e-3,t-past['time'])
                measured_velocity=np.clip((wrist-past['wrist'])/dt,-3,3)
                velocity=.55*measured_velocity+.45*past['velocity']
                if candidate.label in ('left','right') and candidate.label != side:
                    self.flips_prevented += 1
            else:
                velocity=np.zeros(2)
            self.tracks[side]={'time':t,'wrist':wrist,'center':center,
                               'velocity':velocity,'scale':candidate.scale}
            output[side] = candidate
        return output


def _extract_hand_points(landmarks, aspect, recent=frozenset()):
    """Loose pose gating with hysteresis and physical camera-bound checks."""
    if len(landmarks) < 21:
        return {},0
    arr=np.array([[float(p.x),float(p.y)] for p in landmarks[:21]],np.float64)
    if not np.all(np.isfinite(arr)) or np.any(abs(arr)>3):
        return {},0
    measured=arr*np.array([aspect,1.])
    palm=max(_dist(measured[0],measured[9]),1e-5)
    index_reach=_dist(measured[8],measured[5])/max(_dist(measured[6],measured[5]),1e-5)
    index_angle=_angle(measured[5],measured[6],measured[8])
    thumb_sep=_dist(measured[4],measured[5])/palm
    thumb_angle=_angle(measured[2],measured[3],measured[4])
    index_open=(index_reach >= (0.89 if 'index' in recent else 1.02)
                and index_angle >= (91 if 'index' in recent else 99))
    thumb_open=(thumb_sep >= (0.255 if 'thumb' in recent else 0.31)
                and thumb_angle >= (83 if 'thumb' in recent else 94))
    tips={}
    rejected=0
    for name,idx,visible in [('thumb',4,thumb_open),('index',8,index_open)]:
        p=arr[idx]
        # Do not fabricate a coordinate for a tip beyond the field of view.
        inside=(0 <= p[0] <= 1 and 0 <= p[1] <= 1)
        if visible and inside:
            tips[name]=(float(p[0]),float(p[1]))
        else:
            rejected += 1
    return tips,rejected


def parse_mediapipe(result, transform=None, aspect=16/9):
    """Read a Tasks HandLandmarkerResult without depending on MediaPipe here."""
    landmarks=getattr(result,'hand_landmarks',None) or []
    handedness=getattr(result,'handedness',None) or []
    out=[]
    for i,raw in enumerate(landmarks[:2]):
        if len(raw)<21:
            continue
        lm=[]
        for point in raw:
            try:
                x,y= (transform.to_camera(point.x,point.y) if transform is not None
                      else (float(point.x),float(point.y)))
            except (TypeError,ValueError,OverflowError):
                lm=[]
                break
            lm.append(SimpleNamespace(x=x,y=y))
        if len(lm)<21:
            continue
        xy=np.array([[point.x,point.y] for point in lm],np.float64)
        if not np.all(np.isfinite(xy)):
            continue
        cat = handedness[i][0] if i<len(handedness) and handedness[i] else None
        label=str(getattr(cat,'category_name','') or '').lower()
        confidence=float(getattr(cat,'score',0.0) or 0.0)
        # Palm center independent of finger extension; more stable at crossings.
        center=tuple(np.mean(xy[[0,5,9,13,17]],axis=0))
        wrist=tuple(xy[0])
        scale=max(_dist(xy[0]*[aspect,1],xy[9]*[aspect,1]),.01)
        out.append(HandCandidate(wrist,center,scale,label,confidence,lm))
    return out


class TipState:
    def __init__(self, settings):
        self.filter=OneEuro2D(settings)
        self.last_raw=None
        self.last_position=None
        self.velocity=np.zeros(2,dtype=np.float64)
        self.last_observed=None
        self.rejected_outliers=0

    def update(self, raw, t, s):
        pos=_safe_xy(raw)
        if pos is None:
            return False
        if self.last_raw is not None and self.last_observed is not None:
            dt=max(1e-3,t-self.last_observed)
            if dt < .13:
                max_step=s.outlier_base+s.outlier_speed*dt
                if _dist(pos,self.last_raw)>max_step:
                    self.rejected_outliers += 1
                    return False
        if self.last_observed is not None and t-self.last_observed > s.max_coast_seconds:
            # Reacquire cleanly after a fully expired point. Don't smear a new
            # hand into the previous hand's final on-screen location.
            self.filter=OneEuro2D(s)
            self.velocity[:]=0
            self.last_position=None
            self.last_raw=None
        old_pos=self.last_position
        old_t=self.last_observed
        filtered=self.filter.update(pos,t)
        if old_pos is not None and old_t is not None:
            dt=max(.001,t-old_t)
            measured_velocity=np.clip((filtered-old_pos)/dt,-3,3)
            self.velocity=.5*self.velocity+.5*measured_velocity
        self.last_position=filtered
        self.last_raw=pos
        self.last_observed=t
        return True

    def at(self, now, settings):
        if self.last_position is None or self.last_observed is None:
            return None
        gap=max(0., now-self.last_observed)
        if gap>settings.max_coast_seconds:
            return None
        # Zero lag on fresh results, bounded extrapolation on stale results.
        dt=min(gap, settings.max_prediction_seconds)
        pos=self.last_position+self.velocity*dt
        return tuple(np.clip(pos,0,1))


class AdvancedFingerTracker:
    """Track latest detections; predict between sparse asynchronous callbacks."""
    def __init__(self, settings=None):
        self.s = settings or TrackerSettings()
        self.identity=PersistentHands(self.s.identity_memory_seconds)
        self.tips={name:TipState(self.s) for name in POINT_NAMES}
        self.last_observation_time=None
        self.detected_hands=0
        self.detected_tips=0
        self.gated_tips=0
        self.edge_hands=False
        self.large_hands=False
        self.outliers=0
        self.current_visible=set()

    def observe(self, raw_result, timestamp, transform=None, aspect=16/9):
        hands=parse_mediapipe(raw_result,transform=transform,aspect=aspect)
        mapping=self.identity.assign(hands,timestamp)
        self.detected_hands=len(hands)
        self.edge_hands=False
        self.large_hands=False
        observed={}
        rejected=0
        for side,hand in mapping.items():
            self.edge_hands |= (hand.center[0]<.13 or hand.center[0]>.87 or
                                hand.center[1]<.13 or hand.center[1]>.87)
            self.large_hands |= hand.scale>.46
            recent={kind for kind in ('thumb','index')
                    if self.tips[f'{side}_{kind}'].last_observed is not None and
                    timestamp-self.tips[f'{side}_{kind}'].last_observed<.15}
            points,bad=_extract_hand_points(hand.landmarks,aspect,recent)
            rejected+=bad
            for kind,point in points.items():
                observed[f'{side}_{kind}']=point
        accepted=0
        for name,p in observed.items():
            before=self.tips[name].rejected_outliers
            if self.tips[name].update(p,timestamp,self.s):
                accepted+=1
            self.outliers+=self.tips[name].rejected_outliers-before
        self.gated_tips=rejected
        self.detected_tips=accepted
        self.current_visible={name for name,point in observed.items()
                              if name in self.tips and
                              self.tips[name].last_observed==timestamp}
        self.last_observation_time=timestamp

    def project(self, now):
        pts={}; held=set(); age={}
        for name,state in self.tips.items():
            point=state.at(now,self.s)
            if point is not None:
                pts[name]=point
                elapsed=max(0.,now-state.last_observed)
                age[name]=elapsed
                if name not in self.current_visible or elapsed>.11:
                    held.add(name)
        return pts,held,age

    def stats(self, now):
        return {'hands':self.detected_hands, 'tips':self.detected_tips,
                'gated':self.gated_tips,'outliers':self.outliers,
                'flips':self.identity.flips_prevented,
                'age_ms':(max(0,(now-self.last_observation_time)*1000)
                          if self.last_observation_time is not None else 0)}


def adaptive_tracking_width(base, inference_ema_ms, edge=False, large=False):
    """Conservative preprocessor policy; model still has fixed internal input."""
    if base != 'auto':
        return int(base)
    if inference_ema_ms > 53:
        return 640
    if edge and inference_ema_ms and inference_ema_ms<26:
        return 960
    if large and inference_ema_ms and inference_ema_ms<32:
        return 960
    return 768
