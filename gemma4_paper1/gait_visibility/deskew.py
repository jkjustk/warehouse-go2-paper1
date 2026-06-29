"""Per-point motion compensation (deskew) -- INFRASTRUCTURE, not the contribution.

A spinning/solid-state LiDAR captures the points of one "scan" over a finite sweep
time (~50-100 ms). On a trotting robot the sensor pose changes appreciably during that
window, so the raw points are skewed. Deskewing places each point using the sensor pose
at *its own* acquisition timestamp, yielding a motion-corrected cloud in a fixed local
frame. This is a prerequisite for the visibility field, not the headline -- and per the
scientific framing we make NO sub-millimetre accuracy claims about it.

This module is deliberately ROS- and sim-agnostic so the same code runs in unit tests,
in the ROS2 `deskew_node`, and on the Orin NX. The ROS node is a thin adapter that
fills a `PoseInterpolator` from the IMU (orientation) and odometry/base kinematics
(translation) streams and calls `deskew()`.

Pose convention (matches trajectory.Pose and the shelf frame):
    pose at time t = (position p(t) in R^3, rotation R(t) sensor->world 3x3).
Quaternions are (x, y, z, w), the ROS / sensor_msgs/Imu convention.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# quaternion helpers (xyzw)
# --------------------------------------------------------------------------- #
def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.where(n < _EPS, 1.0, n)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(...,4) xyzw quaternion(s) -> (...,3,3) rotation matrix/matrices."""
    q = quat_normalize(q)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), float)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def quat_slerp(q0: np.ndarray, q1: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Spherical linear interpolation between q0 and q1 at fraction(s) tau in [0,1].

    q0, q1 : (...,4); tau : (...) broadcastable. Returns (...,4) xyzw.
    Takes the shorter arc (sign-aligns q1 to q0) and falls back to nlerp for nearly
    parallel quaternions.
    """
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    tau = np.asarray(tau, float)[..., None]

    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)      # shorter arc
    dot = np.abs(dot)

    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.sin(theta)

    near = sin_theta < 1e-6                  # nearly parallel -> linear blend
    w0 = np.where(near, 1.0 - tau, np.sin((1.0 - tau) * theta) / np.where(near, 1.0, sin_theta))
    w1 = np.where(near, tau, np.sin(tau * theta) / np.where(near, 1.0, sin_theta))
    return quat_normalize(w0 * q0 + w1 * q1)


# --------------------------------------------------------------------------- #
# timestamped pose interpolation
# --------------------------------------------------------------------------- #
@dataclass
class PoseInterpolator:
    """Interpolates sensor pose at arbitrary times from timestamped samples.

    times      : (N,) strictly increasing sample times (s).
    positions  : (N,3) sensor positions in the fixed local frame.
    quats      : (N,4) xyzw orientations (sensor->world).

    Linear interpolation for translation, SLERP for rotation. Query times outside
    the sample range are clamped to the endpoints.
    """
    times: np.ndarray
    positions: np.ndarray
    quats: np.ndarray

    def __post_init__(self):
        self.times = np.asarray(self.times, float).ravel()
        self.positions = np.asarray(self.positions, float).reshape(-1, 3)
        self.quats = quat_normalize(np.asarray(self.quats, float).reshape(-1, 4))
        if not (len(self.times) == len(self.positions) == len(self.quats)):
            raise ValueError("times/positions/quats length mismatch")
        if len(self.times) < 1:
            raise ValueError("need at least one pose sample")

    def at(self, query_times: np.ndarray):
        """(M,) query times -> (positions (M,3), rotmats (M,3,3))."""
        qt = np.asarray(query_times, float).ravel()
        t = self.times
        if len(t) == 1:
            pos = np.repeat(self.positions, len(qt), axis=0)
            R = np.repeat(quat_to_rotmat(self.quats[0])[None], len(qt), axis=0)
            return pos, R

        qt_c = np.clip(qt, t[0], t[-1])
        hi = np.clip(np.searchsorted(t, qt_c, side="right"), 1, len(t) - 1)
        lo = hi - 1
        dt = (t[hi] - t[lo])
        tau = np.where(dt > _EPS, (qt_c - t[lo]) / np.where(dt > _EPS, dt, 1.0), 0.0)

        pos = self.positions[lo] + (self.positions[hi] - self.positions[lo]) * tau[:, None]
        quat = quat_slerp(self.quats[lo], self.quats[hi], tau)
        return pos, quat_to_rotmat(quat)


# --------------------------------------------------------------------------- #
# the deskew operation
# --------------------------------------------------------------------------- #
def deskew(points_sensor: np.ndarray, point_times: np.ndarray,
           interp: PoseInterpolator, ref_time=None):
    """Motion-compensate a raw scan.

    points_sensor : (P,3) raw returns in the SENSOR frame at acquisition (range*dir).
    point_times   : (P,) per-point acquisition timestamps (s).
    interp        : PoseInterpolator over the scan window (from IMU + odom).
    ref_time      : if None, output points are in the fixed local/world frame.
                    Otherwise output is expressed in the sensor frame at ref_time
                    (e.g. end-of-scan), the convention many LIO stacks publish.

    Returns (points_out (P,3), origins_out (P,3)) where origins_out[i] is the sensor
    position for point i in the SAME frame as points_out. The visibility field needs
    per-point ray origins, so we return them rather than discarding them.
    """
    points_sensor = np.asarray(points_sensor, float).reshape(-1, 3)
    point_times = np.asarray(point_times, float).ravel()
    pos, R = interp.at(point_times)                       # (P,3), (P,3,3)

    pts_world = np.einsum("pij,pj->pi", R, points_sensor) + pos
    origins_world = pos

    if ref_time is None:
        return pts_world, origins_world

    pos_ref, R_ref = interp.at(np.array([float(ref_time)]))
    pos_ref = pos_ref[0]; R_ref = R_ref[0]
    # express in the sensor frame at ref_time:  x_ref = R_ref^T (x_world - pos_ref)
    pts_ref = (pts_world - pos_ref) @ R_ref
    origins_ref = (origins_world - pos_ref) @ R_ref
    return pts_ref, origins_ref


def rays_from_deskewed(points_world: np.ndarray, origins_world: np.ndarray):
    """Convert a deskewed cloud + per-point origins into (origins, dirs, ranges).

    This is exactly the (origins, dirs, ranges) contract VisibilityField.integrate
    consumes, so the visibility node never has to know whether the cloud came from
    Isaac, a bag, or the robot.
    """
    points_world = np.asarray(points_world, float).reshape(-1, 3)
    origins_world = np.asarray(origins_world, float).reshape(-1, 3)
    vec = points_world - origins_world
    ranges = np.linalg.norm(vec, axis=1)
    dirs = vec / np.where(ranges[:, None] < _EPS, 1.0, ranges[:, None])
    return origins_world, dirs, ranges
