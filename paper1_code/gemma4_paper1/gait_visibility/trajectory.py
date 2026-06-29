"""Sensor-pose trajectories past a shelf.

Three trajectory modes implement the experimental conditions Paper 1 needs:

  static()   - one frozen pose: the single-viewpoint baseline.
  trot()     - the Go2 trotting past the shelf: slow lateral translation PLUS
               gait-induced vertical bob and torso pitch/roll oscillation.
  smoothed() - the *control* the reviewers in your doc demand: the SAME number
               of frames over the SAME lateral pass, but low-pass filtered to
               remove the gait oscillation (constant height, zero pitch/roll).
               Comparing trot vs smoothed isolates the contribution of the
               high-frequency motion you would normally discard as noise, with
               frame count and lateral parallax held constant.

A pose = (origin (3,), R (3,3) world<-sensor) plus its gait phase phi in [0,2pi).
The sensor looks along +x (into the shelf); pitch tilts that look up/down, which
is the component that lets rays angle over the lip and front boxes.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class Pose:
    origin: np.ndarray   # (3,)
    R: np.ndarray        # (3,3), columns = sensor x/y/z axes in world
    phi: float           # gait phase [0, 2pi)
    t: float             # time (s)


def _rot(pitch: float, roll: float, yaw: float = 0.0) -> np.ndarray:
    """Sensor->world rotation. Base sensor frame looks along +x, z up."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])  # pitch about y
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])  # roll about x
    return Rz @ Ry @ Rx


@dataclass
class GaitParams:
    standoff: float = 0.70      # |x| distance in front of shelf face
    z_nom: float = 0.42         # nominal sensor height (m)
    y_span: tuple = (-0.45, 0.45)
    gait_freq: float = 1.6      # gait cycles / s
    n_scans: int = 40
    pass_duration: float = 6.0  # s for the lateral pass
    # oscillation amplitudes (the "disturbances" treated as signal)
    bob_amp: float = 0.04       # +/- 4 cm vertical
    pitch_amp: float = np.deg2rad(5.0)
    roll_amp: float = np.deg2rad(3.0)
    bob_harmonic: float = 2.0   # vertical bob runs at ~2x step freq


def _phase(t, p: GaitParams):
    return (2 * np.pi * p.gait_freq * t) % (2 * np.pi)


def trot(p: GaitParams = GaitParams()):
    ts = np.linspace(0.0, p.pass_duration, p.n_scans)
    ys = np.linspace(p.y_span[0], p.y_span[1], p.n_scans)
    poses = []
    for t, y in zip(ts, ys):
        phi = _phase(t, p)
        z = p.z_nom + p.bob_amp * np.sin(p.bob_harmonic * phi)
        pitch = p.pitch_amp * np.sin(phi)
        roll = p.roll_amp * np.sin(phi + np.pi / 3)
        origin = np.array([-p.standoff, y, z])
        poses.append(Pose(origin, _rot(pitch, roll), phi, t))
    return poses


def smoothed(p: GaitParams = GaitParams()):
    """Low-pass control: identical sampling, oscillation removed."""
    ts = np.linspace(0.0, p.pass_duration, p.n_scans)
    ys = np.linspace(p.y_span[0], p.y_span[1], p.n_scans)
    poses = []
    for t, y in zip(ts, ys):
        origin = np.array([-p.standoff, y, p.z_nom])
        poses.append(Pose(origin, _rot(0.0, 0.0), _phase(t, p), t))
    return poses


def static(p: GaitParams = GaitParams()):
    """Single frozen viewpoint at mid-pass."""
    y = 0.5 * (p.y_span[0] + p.y_span[1])
    origin = np.array([-p.standoff, y, p.z_nom])
    return [Pose(origin, _rot(0.0, 0.0), 0.0, 0.0)]
