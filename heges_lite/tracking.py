"""Experimental camera tracking from RGB features + AI pseudo-depth (no calibrated scale)."""
import cv2
import numpy as np
from dataclasses import dataclass
from geometry import (camera_to_world, intrinsic_matrix, pixels_to_camera,
                      pseudo_depth, depth_for_points)


@dataclass
class PoseResult:
    success: bool
    R: np.ndarray
    t: np.ndarray
    message: str
    changed: bool


class RoughPoseTracker:
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=1500, fastThreshold=9)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reset()

    def reset(self):
        self.previous_descriptors = None
        self.previous_world_points = None
        self.last_R = np.eye(3, dtype=np.float64)
        self.last_t = np.zeros(3, dtype=np.float64)
        self.last_saved_R = None
        self.last_saved_t = None

    def track(self, rgb: np.ndarray, relative_depth: np.ndarray) -> PoseResult:
        h,w = rgb.shape[:2]
        K = intrinsic_matrix(w,h)
        kps, descriptors = self.orb.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),None)
        if descriptors is None or len(kps) < 25:
            return PoseResult(False, self.last_R, self.last_t, 'Not enough visual features; add texture / lighting', False)
        current_uv = np.array([kp.pt for kp in kps], dtype=np.float32)
        z_map, _ = pseudo_depth(cv2.resize(relative_depth, (w,h)))
        R,t = self.last_R.copy(), self.last_t.copy()
        if self.previous_descriptors is not None:
            matches = self.matcher.knnMatch(descriptors, self.previous_descriptors, k=2)
            good = [m for pair in matches if len(pair) == 2 for m,n in [pair] if m.distance < .72 * n.distance]
            if len(good) < 20:
                return PoseResult(False, R, t, f'Tracking lost: {len(good)} matching features', False)
            obj = np.asarray([self.previous_world_points[m.trainIdx] for m in good], np.float32)
            image = np.asarray([current_uv[m.queryIdx] for m in good], np.float32)
            ok,rvec,tvec,inliers = cv2.solvePnPRansac(obj,image,K,None,
                              iterationsCount=140,reprojectionError=4.5,confidence=.99,
                              flags=cv2.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers) < 14:
                return PoseResult(False, R,t,'Tracking lost: inconsistent geometry',False)
            rot_cw,_ = cv2.Rodrigues(rvec)
            new_R = rot_cw.T
            new_t = (-new_R @ tvec.reshape(3)).astype(np.float64)
            movement = np.linalg.norm(new_t - self.last_t)
            tr = np.clip((np.trace(self.last_R.T @ new_R)-1)/2,-1,1)
            rotation = np.degrees(np.arccos(tr))
            if movement > .55 or rotation > 28:
                return PoseResult(False,R,t,'Movement too fast, or unreliable depth; move slowly',False)
            R,t = new_R,new_t
        # Carry this frame's feature points into world coords for the next PnP.
        xyz_cam = depth_for_points(current_uv,z_map,K)
        self.previous_world_points = camera_to_world(xyz_cam,R,t)
        self.previous_descriptors = descriptors
        self.last_R,self.last_t = R,t
        if self.last_saved_R is None:
            changed=True
        else:
            movement = np.linalg.norm(t - self.last_saved_t)
            tr = np.clip((np.trace(self.last_saved_R.T @ R)-1)/2,-1,1)
            rotated = np.degrees(np.arccos(tr))
            changed = movement > .06 or rotated > 3.2
        return PoseResult(True,R,t, 'Tracking OK' if self.last_saved_R is not None else 'First surface captured',changed)

    def mark_saved(self):
        self.last_saved_R = self.last_R.copy()
        self.last_saved_t = self.last_t.copy()
