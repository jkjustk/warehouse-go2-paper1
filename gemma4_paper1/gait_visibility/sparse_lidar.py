"""Sparse multi-line LiDAR model -- vertical beam SPARSITY, not FOV extent.

The FOV sweep in the angular study varied how WIDE the sensor sees. Real LiDARs are
different: a 16/32-line spinning unit or a Livox non-repetitive sensor has a WIDE
vertical FOV but only a few beams, so at working depth the beams are spaced apart and
deep targets fall BETWEEN them. This module models that: beams are cast only at a given
set of vertical elevations (a "line pattern"), with a dense horizontal sweep.

Why gait might matter here even at wide FOV:
    At depth d, a beam at elevation theta lands at height ~ z_sensor + d*tan(theta).
    * Vertical bob (+/- 4 cm) shifts every landing point by a CONSTANT ~+/-0.04 m,
      i.e. an effective elevation dither of only ~+/-(0.04/d) rad (~+/-1.4 deg at d=1.6 m).
    * Body pitch (+/- 5 deg) re-aims every beam by +/- 5 deg directly.
    So pitch sweeps the sparse beams across a much larger vertical band than bob can,
    filling inter-beam gaps a level vertical slide cannot reach. This module lets us
    measure that as the slide-proof margin under realistic beam patterns.

Patterns provided:
    uniform_lines(n, v_fov)        -- n evenly spaced fixed elevations (spinning LiDAR)
    nonrepetitive_lines(n, v_fov)  -- n elevations re-jittered every scan (Livox-style);
                                      a sensor that already fills its own gaps over time,
                                      which competes with gait -- an honest confound.

Consumes/returns the same (origins, dirs, ranges) contract as sensor.scan().
"""
from __future__ import annotations

import numpy as np

from .geometry import nearest_hit
from .scene import Scene
from .trajectory import Pose


def uniform_lines(n_lines: int, v_fov_deg: float) -> np.ndarray:
    """n evenly spaced vertical elevations (radians) spanning +/- v_fov/2."""
    if n_lines == 1:
        return np.array([0.0])
    return np.deg2rad(np.linspace(-v_fov_deg / 2.0, v_fov_deg / 2.0, n_lines))


def nonrepetitive_lines(n_lines: int, v_fov_deg: float, rng) -> np.ndarray:
    """n elevations jittered within their cells -- a fresh pattern each scan."""
    base = uniform_lines(n_lines, v_fov_deg)
    spacing = np.deg2rad(v_fov_deg) / max(n_lines, 1)
    return base + rng.uniform(-0.5, 0.5, size=base.shape) * spacing


def _dirs_for_elevations(elevations_rad: np.ndarray, h_fov_deg: float,
                         h_res_deg: float) -> np.ndarray:
    """Unit ray directions (sensor frame, +x forward) for given vertical lines."""
    h = np.deg2rad(np.arange(-h_fov_deg / 2.0, h_fov_deg / 2.0 + 1e-6, h_res_deg))
    hh, vv = np.meshgrid(h, np.asarray(elevations_rad, float), indexing="ij")
    hh = hh.ravel(); vv = vv.ravel()
    dx = np.cos(vv) * np.cos(hh)
    dy = np.cos(vv) * np.sin(hh)
    dz = np.sin(vv)
    d = np.stack([dx, dy, dz], axis=-1)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def scan_lines(pose: Pose, scene: Scene, elevations_rad: np.ndarray,
               h_fov_deg: float = 90.0, h_res_deg: float = 1.0,
               max_range: float = 3.0):
    """One sweep from a multi-line sensor. Returns (origins, dirs_world, ranges)."""
    d_sensor = _dirs_for_elevations(elevations_rad, h_fov_deg, h_res_deg)
    dirs_world = d_sensor @ pose.R.T
    origins = np.repeat(pose.origin[None, :], dirs_world.shape[0], axis=0)
    mins, maxs = scene.solid_arrays()
    ranges = nearest_hit(origins, dirs_world, mins, maxs, max_range)
    return origins, dirs_world, ranges
