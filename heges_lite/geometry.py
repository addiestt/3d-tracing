"""Geometry and export helpers for Heges Lite. No AI model needed for these functions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2


@dataclass
class SurfacePatch:
    xyz: np.ndarray        # N x 3, OpenCV camera coordinates (X right, Y down, Z forward)
    rgb: np.ndarray        # N x 3, 0..255
    faces: np.ndarray      # M x 3, indices into xyz
    keypoints_xyz: np.ndarray | None = None


def pseudo_depth(relative_prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert larger-is-nearer relative prediction to arbitrary virtual depth.

    NOT metric depth: results can vary between frames and objects. The normalization
    cannot tell the true size or location of a real object.
    """
    d = np.asarray(relative_prediction, dtype=np.float32)
    p05, p95 = np.percentile(d[np.isfinite(d)], (5, 95))
    close = np.clip((d - p05) / max(float(p95 - p05), 1e-6), 0, 1)
    distance = 0.55 + 1.45 * (1.0 - close)
    return distance.astype(np.float32), close.astype(np.float32)


def intrinsic_matrix(w: int, h: int) -> np.ndarray:
    # Approximation: should ultimately come from actual webcam calibration.
    f = 0.95 * float(max(w, h))
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]], dtype=np.float64)


def pixels_to_camera(u: np.ndarray, v: np.ndarray, z: np.ndarray, K: np.ndarray) -> np.ndarray:
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.column_stack((x, y, z)).astype(np.float32)


def depth_for_points(uv: np.ndarray, z_map: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = z_map.shape
    xs = np.clip(np.rint(uv[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.rint(uv[:, 1]).astype(int), 0, h - 1)
    return pixels_to_camera(uv[:, 0], uv[:, 1], z_map[ys, xs], K)


def make_patch(rgb: np.ndarray, relative_prediction: np.ndarray, stride: int = 6,
               cutoff: float = 0.23, discontinuity: float = 0.16) -> SurfacePatch:
    h, w = rgb.shape[:2]
    depth_map = cv2.resize(relative_prediction.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    z_map, closeness = pseudo_depth(depth_map)
    K = intrinsic_matrix(w, h)
    ys = np.arange(0, h, stride, dtype=np.int32)
    xs = np.arange(0, w, stride, dtype=np.int32)
    U, V = np.meshgrid(xs, ys)
    sampled_z = z_map[V, U]
    valid = closeness[V, U] >= cutoff
    flat_valid = valid.ravel()
    xyz_full = pixels_to_camera(U.ravel(), V.ravel(), sampled_z.ravel(), K)
    xyz = xyz_full[flat_valid]
    colors = rgb[V, U].reshape(-1, 3)[flat_valid]

    ny, nx = U.shape
    local_idx = np.full((ny * nx,), -1, dtype=np.int32)
    local_idx[flat_valid] = np.arange(np.sum(flat_valid), dtype=np.int32)
    local_idx = local_idx.reshape(ny, nx)
    # Every adjacent grid cell can yield two triangles. Reject depth discontinuities
    # so that a hand in the foreground does not create a sheet joined to the wall.
    a = local_idx[:-1, :-1]
    b = local_idx[:-1, 1:]
    c = local_idx[1:, :-1]
    d = local_idx[1:, 1:]
    z00 = sampled_z[:-1, :-1]
    z01 = sampled_z[:-1, 1:]
    z10 = sampled_z[1:, :-1]
    z11 = sampled_z[1:, 1:]
    mask1 = (a >= 0) & (b >= 0) & (c >= 0) & ((np.maximum.reduce([z00,z01,z10]) - np.minimum.reduce([z00,z01,z10])) < discontinuity)
    mask2 = (b >= 0) & (d >= 0) & (c >= 0) & ((np.maximum.reduce([z01,z11,z10]) - np.minimum.reduce([z01,z11,z10])) < discontinuity)
    f1 = np.stack([a[mask1], b[mask1], c[mask1]], axis=1)
    f2 = np.stack([b[mask2], d[mask2], c[mask2]], axis=1)
    faces = np.concatenate([f1,f2]).astype(np.int32)
    return SurfacePatch(xyz=xyz, rgb=colors, faces=faces)


def camera_to_world(points: np.ndarray, R_wc: np.ndarray, t_wc: np.ndarray) -> np.ndarray:
    return (points @ R_wc.T + t_wc.reshape(1, 3)).astype(np.float32)


def world_to_view(points: np.ndarray) -> np.ndarray:
    """Change OpenCV's X-right,Y-down,Z-forward to OpenGL's Z-up style."""
    if len(points) == 0:
        return np.empty((0, 3), np.float32)
    return np.column_stack((points[:, 0], points[:, 2], -points[:, 1])).astype(np.float32)


class ScanSession:
    def __init__(self, voxel_size: float = .025, max_patches: int = 45, max_points: int = 120_000):
        self.voxel_size = float(voxel_size)
        self.max_patches = int(max_patches)
        self.max_points = int(max_points)
        self.clear()

    def clear(self):
        self.vertices: list[np.ndarray] = []
        self.colors: list[np.ndarray] = []
        self.triangles: list[np.ndarray] = []
        self.voxels: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.count = 0
        self.vertex_count = 0

    def add_patch(self, patch: SurfacePatch, R_wc: np.ndarray, t_wc: np.ndarray) -> bool:
        if self.count >= self.max_patches or len(patch.xyz) < 30:
            return False
        world_xyz = camera_to_world(patch.xyz, R_wc, t_wc)
        self.vertices.append(world_xyz)
        self.colors.append(patch.rgb)
        self.triangles.append(patch.faces + self.vertex_count)
        self.vertex_count += len(world_xyz)
        self.count += 1
        # Basic spatial deduplication for the live point-cloud preview. Polygon
        # patches are NOT fused into one watertight mesh.
        if len(self.voxels) < self.max_points:
            keys = np.floor(world_xyz / self.voxel_size).astype(np.int32)
            for key, point, color in zip(keys, world_xyz, patch.rgb):
                voxel_key = tuple(key.tolist())
                if voxel_key not in self.voxels:
                    if len(self.voxels) >= self.max_points:
                        break
                    self.voxels[voxel_key] = (point, color)
        return True

    def preview_points(self):
        if not self.voxels:
            return np.empty((0,3), dtype=np.float32), np.empty((0,3), dtype=np.uint8)
        values = list(self.voxels.values())
        return np.array([v[0] for v in values], np.float32), np.array([v[1] for v in values], np.uint8)

    def combined_mesh(self):
        if not self.vertices:
            return (np.empty((0,3),np.float32), np.empty((0,3),np.uint8), np.empty((0,3),np.int32))
        return (np.concatenate(self.vertices), np.concatenate(self.colors), np.concatenate(self.triangles))

    def export_ply(self, dest: str | Path) -> int:
        xyz, rgb = self.preview_points()
        if len(xyz) == 0:
            raise ValueError("No points saved yet. Start scanning first.")
        xyz = world_to_view(xyz)
        data = np.zeros(len(xyz), dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
        for index, key in enumerate(['x','y','z']):
            data[key] = xyz[:, index]
        for index, key in enumerate(['red','green','blue']):
            data[key] = rgb[:, index]
        path = Path(dest)
        with path.open('wb') as f:
            header = ("ply\nformat binary_little_endian 1.0\n"
                      f"element vertex {len(data)}\nproperty float x\nproperty float y\nproperty float z\n"
                      "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            f.write(header.encode('ascii'))
            data.tofile(f)
        return len(data)

    def export_obj(self, dest: str | Path) -> tuple[int,int]:
        xyz, rgb, faces = self.combined_mesh()
        if len(xyz) == 0:
            raise ValueError("No mesh saved yet. Start scanning first.")
        xyz = world_to_view(xyz)
        # Face lists represent overlapping view patches; not welded or watertight.
        with Path(dest).open('w', encoding='ascii') as f:
            f.write('# Heges Lite experimental multi-view patch mesh\n')
            for p, color in zip(xyz, rgb):
                r,g,b = color.astype(np.float32) / 255.0
                f.write(f'v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r:.4f} {g:.4f} {b:.4f}\n')
            for a,b,c in faces:
                f.write(f'f {a+1} {b+1} {c+1}\n')
        return len(xyz), len(faces)
