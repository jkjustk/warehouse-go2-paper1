"""Vertical-slide control trajectory -- the honest "$150 linear slide" baseline.

The reviewer trap (prompt s2.4): "if the benefit is just a vertical sensing baseline,
mount the LiDAR on a cheap motorized linear slide on a wheeled robot." The fully
`smoothed()` control removes ALL gait motion (constant height, zero pitch/roll), so
`trot - smoothed` mixes two things a slide CAN reproduce (vertical translation, lateral
parallax) with the one it cannot (torso pitch/roll).

`vertical_slide()` is the missing fair baseline: it reproduces the trot's EXACT vertical
bob profile but keeps the sensor looking straight ahead (zero pitch/roll), same frame
count and same lateral pass. Therefore:

    trot - vertical_slide   ==  the *slide-proof* margin: what the quadruped's angular
                                 oscillation buys OVER a vertical slide. This is the
                                 number the "why a quadruped" defense actually rests on.

Implemented against the SAME GaitParams and helpers as trajectory.trot/smoothed so the
three trajectories are directly comparable.
"""
from __future__ import annotations

import numpy as np

from .trajectory import Pose, GaitParams, _rot, _phase


def vertical_slide(p: GaitParams = GaitParams()):
    """Vertical-translation-only control: trot's bob, zero pitch/roll.

    Same sampling (ts, ys) and same bob height profile as trot(); the only difference
    from trot() is that the sensor orientation is held level (no pitch/roll). The only
    difference from smoothed() is that the height oscillation is retained.
    """
    ts = np.linspace(0.0, p.pass_duration, p.n_scans)
    ys = np.linspace(p.y_span[0], p.y_span[1], p.n_scans)
    poses = []
    for t, y in zip(ts, ys):
        phi = _phase(t, p)
        z = p.z_nom + p.bob_amp * np.sin(p.bob_harmonic * phi)   # identical to trot
        origin = np.array([-p.standoff, y, z])
        poses.append(Pose(origin, _rot(0.0, 0.0), phi, t))       # level: no pitch/roll
    return poses
