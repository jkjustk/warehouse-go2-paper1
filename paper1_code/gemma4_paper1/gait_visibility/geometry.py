"""Geometry primitives for the gait-conditioned visibility field.

Coordinate convention (local shelf frame, metres):
    x : depth INTO the shelf   (x = 0 at the open shelf face, +x deeper)
    y : lateral, along the aisle
    z : vertical (up)

Everything here is sim- and ROS-agnostic. No Open3D / PCL dependency so the
research core runs and is unit-testable anywhere; the hot loops can later be
ported to C++/Open3D for the Orin NX if runtime demands it.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-9


class VoxelGrid:
    """Uniform axis-aligned voxel grid over a rectangular ROI."""

    def __init__(self, min_corner, max_corner, voxel_size: float):
        self.min_corner = np.asarray(min_corner, dtype=np.float64)
        self.max_corner = np.asarray(max_corner, dtype=np.float64)
        self.voxel_size = float(voxel_size)
        extent = self.max_corner - self.min_corner
        self.dims = np.maximum(1, np.ceil(extent / self.voxel_size).astype(int))

    @property
    def n_voxels(self) -> int:
        return int(np.prod(self.dims))

    def world_to_index(self, pts: np.ndarray) -> np.ndarray:
        """(N,3) world points -> (N,3) integer voxel indices (may be OOB)."""
        idx = np.floor((pts - self.min_corner) / self.voxel_size).astype(np.int64)
        return idx

    def in_bounds(self, idx: np.ndarray) -> np.ndarray:
        return np.all((idx >= 0) & (idx < self.dims), axis=-1)

    def flat_index(self, idx: np.ndarray) -> np.ndarray:
        """(N,3) in-bounds indices -> (N,) linear indices (C order)."""
        return (idx[:, 0] * self.dims[1] + idx[:, 1]) * self.dims[2] + idx[:, 2]

    def index_centers(self, idx: np.ndarray) -> np.ndarray:
        return self.min_corner + (idx + 0.5) * self.voxel_size

    def all_centers(self) -> np.ndarray:
        ii, jj, kk = np.meshgrid(
            np.arange(self.dims[0]), np.arange(self.dims[1]),
            np.arange(self.dims[2]), indexing="ij")
        idx = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=-1)
        return self.index_centers(idx)


def ray_aabb(origins: np.ndarray, dirs: np.ndarray,
             box_min: np.ndarray, box_max: np.ndarray):
    """Vectorised slab test for R rays against B axis-aligned boxes.

    origins/dirs : (R,3); box_min/box_max : (B,3) (dirs need not be unit).
    Returns (t_enter, t_exit, hit) each (R,B). t_enter is clamped to >=0;
    `hit` is True when the (forward) ray overlaps the box.
    """
    o = origins[:, None, :]                       # (R,1,3)
    d = dirs[:, None, :]                           # (R,1,3)
    inv = 1.0 / np.where(np.abs(d) < _EPS, _EPS, d)
    bmin = box_min[None, :, :]                     # (1,B,3)
    bmax = box_max[None, :, :]
    t1 = (bmin - o) * inv
    t2 = (bmax - o) * inv
    t_near = np.minimum(t1, t2).max(axis=-1)       # (R,B)
    t_far = np.maximum(t1, t2).min(axis=-1)        # (R,B)
    hit = (t_near <= t_far) & (t_far >= 0.0)
    t_enter = np.maximum(t_near, 0.0)
    return t_enter, t_far, hit


def nearest_hit(origins: np.ndarray, dirs: np.ndarray,
                box_min: np.ndarray, box_max: np.ndarray,
                max_range: float) -> np.ndarray:
    """Distance along each ray to the nearest solid surface, or max_range."""
    t_enter, t_far, hit = ray_aabb(origins, dirs, box_min, box_max)
    t = np.where(hit, t_enter, np.inf)             # (R,B)
    t_min = t.min(axis=1)                          # (R,)
    return np.minimum(t_min, max_range)
