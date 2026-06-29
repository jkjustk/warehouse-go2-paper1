"""gait_visibility -- pure-Python research core for Paper 1.

Gait-Conditioned Multi-View LiDAR Reconstruction for Occluded Shelf Inspection.

The package is sim- and ROS-agnostic: it consumes (origins, dirs, ranges) tuples
and ground-truth volume labels, and produces a probabilistic visibility field plus
the Milestone-0 metrics. Nothing here imports ROS2 or Isaac; those live at the edges
(Phase 2) and call into this core unchanged.

Coordinate convention (local shelf frame, metres):
    x : depth INTO the shelf (x=0 at the open face, +x deeper)
    y : lateral, along the aisle
    z : vertical (up)
"""
from __future__ import annotations

from .geometry import VoxelGrid, ray_aabb, nearest_hit
from .scene import Box, Scene, build_default_scene
from .trajectory import Pose, GaitParams, trot, smoothed, static
from .sensor import LidarSpec, scan
from .visibility import VisibilityField
from .gait_phase import estimate_phase, to_bins, circular_rmse
from .deskew import (PoseInterpolator, deskew, rays_from_deskewed,
                     quat_slerp, quat_to_rotmat, quat_normalize)
from . import metrics

__all__ = [
    "VoxelGrid", "ray_aabb", "nearest_hit",
    "Box", "Scene", "build_default_scene",
    "Pose", "GaitParams", "trot", "smoothed", "static",
    "LidarSpec", "scan",
    "VisibilityField",
    "estimate_phase", "to_bins", "circular_rmse",
    "PoseInterpolator", "deskew", "rays_from_deskewed",
    "quat_slerp", "quat_to_rotmat", "quat_normalize",
    "metrics",
]
