"""Minimal ray-traced LiDAR model.

Stands in for Isaac Sim's RTX-LiDAR: given a sensor Pose and a Scene, cast a
grid of rays over the sensor FOV and return each ray's world direction and the
distance to the nearest solid (clamped to max_range). This is the only place
sim geometry enters; the visibility core consumes (origins, dirs, ranges).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .geometry import nearest_hit
from .scene import Scene
from .trajectory import Pose


@dataclass
class LidarSpec:
    h_fov_deg: float = 90.0      # horizontal FOV (full)
    v_fov_deg: float = 40.0      # vertical FOV (full) - wide enough that pitch matters
    h_res_deg: float = 1.0
    v_res_deg: float = 1.0
    max_range: float = 3.0


def _ray_dirs(spec: LidarSpec) -> np.ndarray:
    """Unit ray directions in the SENSOR frame (looking along +x)."""
    h = np.deg2rad(np.arange(-spec.h_fov_deg / 2, spec.h_fov_deg / 2 + 1e-6, spec.h_res_deg))
    v = np.deg2rad(np.arange(-spec.v_fov_deg / 2, spec.v_fov_deg / 2 + 1e-6, spec.v_res_deg))
    hh, vv = np.meshgrid(h, v, indexing="ij")
    hh = hh.ravel(); vv = vv.ravel()
    # +x forward, azimuth about z (-> y), elevation about y (-> z)
    dx = np.cos(vv) * np.cos(hh)
    dy = np.cos(vv) * np.sin(hh)
    dz = np.sin(vv)
    d = np.stack([dx, dy, dz], axis=-1)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def scan(pose: Pose, scene: Scene, spec: LidarSpec = LidarSpec()):
    """Return (origins (R,3), dirs_world (R,3), ranges (R,)) for one sweep."""
    d_sensor = _ray_dirs(spec)
    dirs_world = d_sensor @ pose.R.T
    origins = np.repeat(pose.origin[None, :], dirs_world.shape[0], axis=0)
    mins, maxs = scene.solid_arrays()
    ranges = nearest_hit(origins, dirs_world, mins, maxs, spec.max_range)
    return origins, dirs_world, ranges
