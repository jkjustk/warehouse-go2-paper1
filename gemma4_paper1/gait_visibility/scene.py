"""Synthetic warehouse-shelf scene with controlled, labelled occlusions.

Stands in for the Isaac Sim RTX-LiDAR scene so the whole visibility pipeline
can be developed and the Milestone-0 question answered offline. Replacing this
module with the Isaac ROS2 bridge (publishing /utlidar/cloud_points etc.) is
the only change needed to move sim->real; the rest of the core is unchanged.

A scene is a collection of axis-aligned boxes (the solids rays terminate on)
plus ground-truth volume labels:
    cavity_mask  : free shelf-interior voxels that *could* be observed
    deep_mask    : cavity voxels beyond a depth threshold (the hard region)
    hidden_mask  : near-face voxels of back-row boxes (hidden objects to recover)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .geometry import VoxelGrid


@dataclass
class Box:
    """Axis-aligned box [min, max] in the local shelf frame."""
    lo: tuple
    hi: tuple
    label: str = ""

    def as_arrays(self):
        return np.asarray(self.lo, float), np.asarray(self.hi, float)


@dataclass
class Scene:
    solids: list = field(default_factory=list)      # boxes rays hit
    hidden_boxes: list = field(default_factory=list)  # subset to "recover"
    shelf_lo: tuple = (0.0, -0.6, 0.20)
    shelf_hi: tuple = (1.40, 0.60, 0.55)
    deep_thresh: float = 0.80

    def solid_arrays(self):
        mins = np.array([b.as_arrays()[0] for b in self.solids])
        maxs = np.array([b.as_arrays()[1] for b in self.solids])
        return mins, maxs

    # --- ground-truth volume labels on a given grid -----------------------
    def label_volume(self, grid: VoxelGrid):
        centers = grid.all_centers()                          # (V,3)
        lo = np.asarray(self.shelf_lo); hi = np.asarray(self.shelf_hi)
        inside_shelf = np.all((centers >= lo) & (centers <= hi), axis=1)

        # cavity = inside the shelf interior but NOT inside a solid box
        in_solid = np.zeros(len(centers), bool)
        for b in self.solids:
            blo, bhi = b.as_arrays()
            in_solid |= np.all((centers >= blo) & (centers <= bhi), axis=1)
        cavity = inside_shelf & ~in_solid

        deep = cavity & (centers[:, 0] >= self.deep_thresh)

        # hidden = thin near-face shell (front face, +/- one voxel) of back boxes
        hidden = np.zeros(len(centers), bool)
        vs = grid.voxel_size
        for b in self.hidden_boxes:
            blo, bhi = b.as_arrays()
            near_face = (np.abs(centers[:, 0] - blo[0]) <= vs) & \
                        (centers[:, 1] >= blo[1] - vs) & (centers[:, 1] <= bhi[1] + vs) & \
                        (centers[:, 2] >= blo[2] - vs) & (centers[:, 2] <= bhi[2] + vs)
            hidden |= near_face
        return cavity, deep, hidden


def build_default_scene() -> Scene:
    """A single shelf level with a front lip, two front-row occluders, and
    two hidden back-row boxes tucked behind them."""
    solids = [
        # shelf shell (open at the front face x=0)
        Box((1.40, -0.60, 0.18), (1.46, 0.60, 0.57), "back_wall"),
        Box((0.00, -0.60, 0.16), (1.46, 0.60, 0.20), "floor"),
        Box((0.00, -0.60, 0.55), (1.46, 0.60, 0.59), "ceiling"),
        Box((0.00, -0.66, 0.16), (1.46, -0.60, 0.59), "side_left"),
        Box((0.00,  0.60, 0.16), (1.46,  0.66, 0.59), "side_right"),
        # front lip: low bar across the opening -> blocks shallow upward sight lines
        Box((0.00, -0.60, 0.20), (0.05, 0.60, 0.30), "front_lip"),
        # front-row occluders (the boxes you can plainly see)
        Box((0.10, -0.45, 0.20), (0.35, -0.05, 0.50), "front_box_L"),
        Box((0.10,  0.08, 0.20), (0.35,  0.45, 0.50), "front_box_R"),
    ]
    hidden = [
        Box((0.95, -0.40, 0.20), (1.20, -0.05, 0.48), "hidden_box_L"),
        Box((0.95,  0.10, 0.20), (1.20,  0.42, 0.46), "hidden_box_R"),
    ]
    solids = solids + hidden
    return Scene(solids=solids, hidden_boxes=hidden)
